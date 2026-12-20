"""Opt-in initial-state coordinate observations, never a gradient parity gate.

Native: after outer prepare_grads, before clipping; only owned FP32 optimizer
shards are valid after reduce-scatter. DeepSpeed: each populated FP32 subgroup
at entry to unscale_and_clip_grads, with loss_scale == 1. Neither observer
changes gradients, synchronization policy, clipping or optimizer algorithms.
CPU contracts do not qualify either GPU lifecycle. Diagnostic timings include
observer transfers and must not be ranked against uninstrumented controls.
"""
from contextlib import contextmanager
import hashlib
import importlib
import json
import math
import re

from comparison_control import MODEL_SHA, ROWS_SHA, need, replaced, source_pin

MODE = "initial-v1"
DIMENSIONS = dict(layers=36, hidden=4096, intermediate=12288, heads=32, groups=8, head_dim=128, vocab=262145)
TIMING_SCOPE = "Diagnostic run: gradient/weight coordinate transfers are inside update timing; no performance comparison."
RUNTIME_PINS = {
    "trl": {
        "deepspeed.runtime.zero.stage3": "e2a7c74e1f2140f86a2e8b5a482123a2f7af0f90d8fc510efbece07b8bb129a9",
        "deepspeed.utils.tensor_fragment": "92656f867d94ed388457a24d0db15b3dfca71560130666c4c335dbcbf798f79f",
        "deepspeed.runtime.engine": "c20ff4a4de5c3efb04dac05a92e26b254aaf579ee815659f84073b8b9e917de1",
        "deepspeed.runtime.zero.partition_parameters": "ff15a4e3c6202787e7892e7859270fac12deaa381d8815dda609610d74ea521f",
        "deepspeed.runtime.comm.coalesced_collectives": "dad76d340ebcb8e352baa66e965fb84ffa7679aa36c028422ec454231334051f",
    },
    "megatron": {
        "megatron.core.optimizer.optimizer": "11731ea990d9e702d57457b1be68e4d0fe1acb3776d5f06f56d6484c2da66e47",
        "megatron.core.optimizer.distrib_optimizer": "712b26ea25bcf6a70a4cb2551000b2ead9fdf640b16a05ccd52bce64b142c17f",
        "megatron.core.optimizer.clip_grads": "ac8685112ffcd0d51f62dce4932e83bf7b0365db6e3ed32e10ec36899733a1ba",
        "megatron.core.distributed.param_and_grad_buffer": "8fef394a02510f44c7e7e9ea0775b636e472e4f9d0918f7dcae4fad805d67099",
        "megatron.core.transformer.transformer_layer": "712585dd174b2d4a2a17c2a2ddd26646a1a82165fe6637e44020b986d2b8f0ad",
    },
}


def bind_runtime_sources(framework, sources):
    """Require actual imported files from the inspected lifecycle, before training."""
    for module, expected in RUNTIME_PINS[framework].items():
        observed = source_pin(importlib.import_module(module))
        need(observed["sha256"] == expected, "Gradient observer runtime source changed: " + module)
        sources["gradient_runtime_"+module] = observed


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def canonical_shapes(dim=DIMENSIONS):
    h, f, d = dim["hidden"], dim["intermediate"], dim["head_dim"]
    shapes = {"model.embed_tokens.weight": (dim["vocab"], h), "lm_head.weight": (dim["vocab"], h),
              "model.norm.weight": (h,)}
    for layer in range(dim["layers"]):
        for suffix, shape in {
            "input_layernorm.weight": (h,), "post_attention_layernorm.weight": (h,),
            "self_attn.q_norm.weight": (d,), "self_attn.k_norm.weight": (d,),
            "self_attn.q_proj.weight": (dim["heads"]*d, h),
            "self_attn.k_proj.weight": (dim["groups"]*d, h),
            "self_attn.v_proj.weight": (dim["groups"]*d, h), "self_attn.o_proj.weight": (h, h),
            "mlp.gate_proj.weight": (f, h), "mlp.up_proj.weight": (f, h), "mlp.down_proj.weight": (h, f),
        }.items():
            shapes[f"model.layers.{layer}.{suffix}"] = shape
    return shapes


def coordinates(shape, extra_rows=()):
    """Predeclared Cartesian first/middle/last indices; includes last physical row.

    This small deterministic subset covers every parameter tensor, not every
    element; zero selected embedding gradients cannot imply a zero whole tensor.
    """
    axes = [sorted({0, length//2, length-1}) for length in shape]
    axes[0] = sorted(set(axes[0]) | set(extra_rows))
    if len(shape) == 1:
        return [(i,) for i in axes[0]]
    return [(i,j) for i in axes[0] for j in axes[1]]


def coordinate_manifest(dim, token_rows):
    return {name:coordinates(shape,token_rows if name in ("model.embed_tokens.weight","lm_head.weight") else ())
            for name,shape in canonical_shapes(dim).items()}


def expected_contract(rows, dim=DIMENSIONS):
    """Derive coordinates from independently selected dimensions and frozen rows."""
    need(len(rows) >= 8, "Trace requires the first eight frozen rows.")
    tokens = [token for row in rows[:8] for token in row["tokens"][:-1]]
    need(bool(tokens) and all(type(token) is int and 0 <= token < dim["vocab"] for token in tokens),
         "Frozen input tokens are empty or outside the declared vocabulary.")
    token_rows = sorted(set(tokens))
    return dict(mode=MODE, update=0, source_model_sha256=MODEL_SHA, rows_sha256=ROWS_SHA,
                batch_sha256=digest(rows[:8]), global_denominator=122,
                dimensions=dim, token_rows=token_rows,
                coordinate_rule="Cartesian first/middle/last; embedding/head additionally cover every first-batch input token row",
                coordinate_manifest_sha256=digest(coordinate_manifest(dim,token_rows)),
                numerical_parity_qualified=False, gradient_parity_qualified=False,
                timing_scope=TIMING_SCOPE)


def flat_index(coordinate, shape):
    need(len(coordinate) == len(shape) and all(type(i) is int and 0 <= i < n for i,n in zip(coordinate,shape)),
         "Coordinate escaped its declared tensor.")
    index = 0
    for i, size in zip(coordinate, shape):
        index = index*size+i
    return index


def native_mapping(name, global_layers, dim=DIMENSIONS):
    """Canonical HF tensor and source-row mapping for the pinned Qwen3 bridge."""
    direct = {"embedding.word_embeddings.weight": "model.embed_tokens.weight", "output_layer.weight": "lm_head.weight",
              "decoder.final_layernorm.weight": "model.norm.weight"}
    if name in direct:
        required_layer = 0 if name == "embedding.word_embeddings.weight" else dim["layers"]-1
        need(required_layer in global_layers.values(), "Native direct parameter is on the wrong pipeline stage.")
        return [(direct[name], "identity")]
    match = re.fullmatch(r"decoder.layers.(\d+).(.+)", name)
    need(match is not None and int(match[1]) in global_layers, "Unknown native parameter: " + name)
    layer, suffix = global_layers[int(match[1])], match[2]
    need(0 <= layer < dim["layers"], "Invalid global pipeline layer number.")
    prefix = f"model.layers.{layer}."
    direct = {
        "self_attention.linear_qkv.layer_norm_weight": "input_layernorm.weight",
        "mlp.linear_fc1.layer_norm_weight": "post_attention_layernorm.weight",
        "self_attention.q_layernorm.weight": "self_attn.q_norm.weight",
        "self_attention.k_layernorm.weight": "self_attn.k_norm.weight",
        "self_attention.linear_proj.weight": "self_attn.o_proj.weight",
        "mlp.linear_fc2.weight": "mlp.down_proj.weight",
    }
    if suffix in direct:
        return [(prefix+direct[suffix], "identity")]
    if suffix == "self_attention.linear_qkv.weight":
        return [(prefix+f"self_attn.{part}_proj.weight", part) for part in "qkv"]
    need(suffix == "mlp.linear_fc1.weight", "Unknown native layer parameter: " + name)
    return [(prefix+"mlp.gate_proj.weight", "gate"), (prefix+"mlp.up_proj.weight", "up")]


def source_coordinate(coordinate, transform, dim=DIMENSIONS):
    if transform in ("identity", "gate"):
        return coordinate
    row, column = coordinate
    if transform == "up":
        return row+dim["intermediate"], column
    need(transform in "qkv" and len(transform) == 1, "Unknown tensor transform.")
    d, per_group = dim["head_dim"], dim["heads"]//dim["groups"]
    head, lane = divmod(row, d)
    if transform == "q":
        group, within = divmod(head, per_group)
    else:
        group, within = head, per_group + int(transform == "v")
    return (group*(per_group+2)+within)*d+lane, column


def expected_source_shape(canonical, transform, dim=DIMENSIONS):
    shape = canonical_shapes(dim)[canonical]
    if transform in ("q", "k", "v"):
        return ((dim["heads"]+2*dim["groups"])*dim["head_dim"], dim["hidden"])
    if transform in ("gate", "up"):
        return (2*dim["intermediate"], dim["hidden"])
    return shape


def shard_entries(name, mapping, shape, start, end, grad, master, model_values, *, dim=DIMENSIONS, token_rows=()):
    """Read only the owned flat interval, retaining both canonical and source coordinates."""
    need(0 <= start < end <= math.prod(shape), "Invalid optimizer-owned interval.")
    need(str(grad.dtype) == str(master.dtype) == "torch.float32" and grad.numel() >= end-start
         and master.numel() >= end-start, "Require populated FP32 master gradient/weight shards.")
    need(str(model_values.dtype) == "torch.bfloat16" and model_values.numel() >= end-start,
         "Require the corresponding BF16 model partition.")
    entries = []
    shapes, manifest = canonical_shapes(dim), coordinate_manifest(dim,token_rows)
    for canonical, transform in mapping:
        need(tuple(shape) == expected_source_shape(canonical, transform, dim), "Mapped native shape differs.")
        for coord in manifest[canonical]:
            source = source_coordinate(coord, transform, dim)
            offset = flat_index(source, shape)
            if start <= offset < end:
                local = offset-start
                values = [float(t.detach().reshape(-1)[local]) for t in (grad,master,model_values)]
                need(all(math.isfinite(v) for v in values), "Nonfinite observed gradient/weight coordinate.")
                need(values[1] == values[2], "Initial FP32 master and BF16 model weights differ.")
                entries.append(dict(name=canonical, shape=list(shapes[canonical]), coordinate=list(coord),
                                    source_name=name, source_shape=list(shape), source_coordinate=list(source),
                                    source_flat_index=offset, owned_interval=[start,end], local_index=local,
                                    gradient=values[0], master_before=values[1], model_before=values[2]))
    return entries


class GradientTrace:
    def __init__(self, recorder, sources, *, dim=DIMENSIONS):
        self.recorder, self.sources, self.dim = recorder, sources, dim
        self.entries, self.post_reads = [], []
        self.captures = 0
        self.contract = expected_contract(recorder.rows,dim)
        self.token_rows = self.contract["token_rows"]
        sources["gradient_trace"] = source_pin(type(self))

    def record_shard(self, name, mapping, shape, start, end, grad, master, model_values, *, sub_group_id=None):
        entries = shard_entries(name, mapping, shape, start, end, grad, master, model_values,
                                dim=self.dim,token_rows=self.token_rows)
        if sub_group_id is not None:
            for entry in entries:
                entry["sub_group_id"] = sub_group_id
        self.entries.extend(entries)
        self.post_reads.extend((entry,master) for entry in entries)

    def finish(self, lifecycle, ownership):
        need(self.recorder.step == 0 and self.recorder.denominator == 122 and self.captures > 0,
             "Trace must observe the first global update.")
        for entry,master in self.post_reads:
            value = float(master.detach().reshape(-1)[entry["local_index"]])
            need(math.isfinite(value), "Nonfinite first updated master weight.")
            entry.update(master_after=value, master_delta=value-entry["master_before"])
        self.recorder.record("initial-gradient-trace", contract=self.contract, rank=self.recorder.rank,
                             local_row_indices=list(self.recorder.sample_ids), lifecycle=lifecycle, ownership=ownership,
                             captures=self.captures, entries=self.entries, observed_sources=self.sources.copy())

    @contextmanager
    def native_update(self, optimizer, models, parallel):
        if self.recorder.step != 0:
            yield
            return
        need(len(models) == 1, "Trace supports one non-interleaved native model chunk.")
        model = models[0]
        while hasattr(model, "module"):
            model = model.module
        pp = parallel.get_pipeline_model_parallel_rank()
        layers = {i:layer.layer_number-1 for i,layer in enumerate(model.decoder.layers)}
        need(list(layers.values()) == list(range(pp*9,(pp+1)*9)), "Native PP layer ownership differs from PP4.")
        need(model.share_embeddings_and_output_weights is False, "Trace requires untied embedding/head weights.")
        parameters = list(model.named_parameters())
        mapping = {name:native_mapping(name,layers,self.dim) for name,p in parameters if p.requires_grad}
        children = getattr(optimizer, "chained_optimizers", [optimizer])
        original = optimizer.prepare_grads
        self.sources["gradient_native_prepare"] = source_pin(original)
        self.sources["gradient_native_step"] = source_pin(type(optimizer).step)
        for index,child in enumerate(children):
            self.sources[f"gradient_native_shards_{index}"] = source_pin(type(child))
            need(child.grad_scaler is None and child.config.bf16 and not child.config.fp16
                 and not child.config.use_precision_aware_optimizer_no_fp8_or_ds_fp8,
                 "Trace requires unscaled BF16 with ordinary FP32 master gradients.")

        def prepared(*args, **kwargs):
            result = original(*args, **kwargs)
            need(not result and self.captures == 0, "Native prepare_grads failed or repeated.")
            for name,p in parameters:
                if not p.requires_grad:
                    continue
                owners = [child for child in children if p in child.model_param_gbuf_map]
                need(len(owners) <= 1, "Native parameter has duplicate optimizer ownership.")
                if not owners:
                    continue  # This DP rank owns no part; the companion rank must supply it.
                owner = owners[0]
                interval = owner._get_model_param_range_map(p)["param"]
                main = p.main_param
                need(main is not None and p.main_param_sharded and main.numel() == interval.end-interval.start,
                     "Native master parameter does not match its actual range map.")
                # Whole p.main_grad contains other ranks' unreduced regions: never read it wholesale.
                self.record_shard(name,mapping[name],tuple(p.shape),interval.start,interval.end,
                                  main.grad,main,p.detach().reshape(-1)[interval.start:interval.end])
            self.captures += 1
            return result

        with replaced(optimizer,"prepare_grads",prepared):
            yield
        self.finish("after-outer-prepare_grads-before-native-clipping", dict(
            pipeline_rank=pp, data_parallel_rank=parallel.get_data_parallel_rank(),
            data_parallel_world_size=parallel.get_data_parallel_group().size(),
            shard_basis="actual distributed optimizer param range; post-reduce-scatter FP32 main.grad"))

    @contextmanager
    def deepspeed_update(self, engine, distributed):
        if self.recorder.step != 0:
            yield
            return
        optimizer = engine.optimizer
        need(optimizer.offload_optimizer is False and optimizer.swap_optimizer is False
             and float(optimizer.loss_scale) == 1.0, "Trace excludes offload/swap and scaled gradients.")
        rank = distributed.get_rank(optimizer.dp_process_group)
        need(distributed.get_world_size(optimizer.dp_process_group) == 8, "Trace requires DP8 ZeRO3.")
        names = {id(p):name for name,p in engine.module.named_parameters()}
        need(set(names.values()) == set(canonical_shapes(self.dim)), "Actual HF parameter names differ from trace contract.")
        original = optimizer.unscale_and_clip_grads
        self.sources["gradient_deepspeed_clip"] = source_pin(original)
        self.sources["gradient_deepspeed_step"] = source_pin(optimizer.step)

        def before_clip(sub_group_id, total_norm):
            need(sub_group_id == self.captures and float(optimizer.loss_scale) == 1.0,
                 "DeepSpeed subgroup ordering or loss scale changed.")
            flat = optimizer.fp32_partitioned_groups_flat[sub_group_id]
            need(flat.grad is not None, "DeepSpeed FP32 subgroup gradient has not been populated.")
            for p in optimizer.fp16_groups[sub_group_id]:
                name = names[id(p)]
                shape = tuple(p.ds_shape)
                need(shape == canonical_shapes(self.dim)[name] and p.requires_grad
                     and p.ds_numel == math.prod(shape), "ZeRO parameter shape/gradient population differs.")
                group, offset, count = optimizer.grad_position[optimizer.get_param_id(p)]
                need(group == sub_group_id and count == p.ds_tensor.numel()
                     and count == (p.ds_numel+7)//8 and offset >= 0 and offset+count <= flat.numel(),
                     "ZeRO partition-to-subgroup mapping differs.")
                start, end = rank*count, min((rank+1)*count,p.ds_numel)
                if start < end:  # Final partitions of a small parameter can contain padding only.
                    self.record_shard(name,[(name,"identity")],shape,start,end,
                                      flat.grad.narrow(0,offset,count),flat.narrow(0,offset,count),p.ds_tensor,
                                      sub_group_id=sub_group_id)
            self.captures += 1
            return original(sub_group_id,total_norm)

        with replaced(optimizer,"unscale_and_clip_grads",before_clip):
            yield
        need(self.captures == len(optimizer.fp16_groups), "DeepSpeed skipped a subgroup capture.")
        self.finish("populated-fp32-subgroup-before-unscale_and_clip_grads-loss-scale-one", dict(
            data_parallel_rank=rank, data_parallel_world_size=8,
            shard_basis="actual grad_position FP32 subgroup interval; contiguous ceil(numel/DP) parameter partition"))


def assemble(events, framework, rows, *, dim=DIMENSIONS):
    """Validate coverage against caller-selected frozen rows and dimensions.

    An outer auditor owns observed_sources vs RUNTIME_PINS, actual-input events,
    scheduler/rank/request joins, collection hashes and checkpoint receipts.
    Values remain producer claims; this does not independently verify gradients.
    """
    need(framework in ("trl", "megatron") and len(events) == 8, "Require eight initial trace events.")
    need({e["rank"] for e in events} == set(range(8)), "Duplicate or missing trace ranks.")
    contract = events[0]["contract"]
    need(contract == expected_contract(rows,dim), "Trace differs from the expected frozen-input/dimension contract.")
    shapes = canonical_shapes(dim)
    manifest = coordinate_manifest(dim,contract["token_rows"])
    result, native_intervals, subgroups = {}, {}, {}
    for event in events:
        need(event["step"] == 0 and event["contract"] == contract, "Trace contracts differ.")
        lifecycle = ("populated-fp32-subgroup-before-unscale_and_clip_grads-loss-scale-one" if framework == "trl"
                     else "after-outer-prepare_grads-before-native-clipping")
        need(event["kind"] == "initial-gradient-trace" and event["lifecycle"] == lifecycle
             and type(event["captures"]) is int and event["captures"] > 0,
             "Wrong gradient observation lifecycle.")
        need(event["captures"] == (events[0]["captures"] if framework == "trl" else 1),
             "Gradient capture count differs from the declared lifecycle.")
        need(event["ownership"]["data_parallel_world_size"] == (8 if framework == "trl" else 2),
             "Gradient data-parallel world size differs.")
        rank = event["rank"]
        expected_rows = [rank] if framework == "trl" else [2*i+rank%2 for i in range(4)]
        need(event["local_row_indices"] == expected_rows, "Trace row ownership differs.")
        for entry in event["entries"]:
            key = (entry["name"], tuple(entry["coordinate"]))
            need(entry["name"] in shapes and tuple(entry["shape"]) == shapes[entry["name"]]
                 and key not in result, "Wrong shape or duplicate coordinate owner.")
            need(entry["master_before"] == entry["model_before"], "Initial model/master coordinate mismatch.")
            coord = tuple(entry["coordinate"])
            if framework == "trl":
                need(entry["source_name"] == entry["name"], "TRL parameter name mapping differs.")
                transform = "identity"
                need(event["ownership"]["data_parallel_rank"] == rank, "TRL DP ownership differs.")
                subgroup = entry["sub_group_id"]
                need(type(subgroup) is int and 0 <= subgroup < event["captures"], "Invalid DeepSpeed subgroup capture.")
                need(subgroups.setdefault(entry["name"],subgroup) == subgroup,
                     "DeepSpeed parameter subgroup differs across ranks.")
            else:
                pp = rank//2
                need(event["ownership"]["pipeline_rank"] == pp and event["ownership"]["data_parallel_rank"] == rank%2,
                     "Native PP/DP ownership differs.")
                mapped = dict(native_mapping(entry["source_name"],{i:pp*9+i for i in range(9)},contract["dimensions"]))
                need(entry["name"] in mapped, "Native canonical parameter mapping differs.")
                transform = mapped[entry["name"]]
            source = source_coordinate(coord, transform, contract["dimensions"])
            shape = expected_source_shape(entry["name"],transform,contract["dimensions"])
            need(tuple(entry["source_coordinate"]) == source and tuple(entry["source_shape"]) == shape,
                 "Source coordinate mapping differs.")
            offset = flat_index(source,shape)
            start,end = entry["owned_interval"]
            need(0 <= start <= offset < end <= math.prod(shape) and entry["source_flat_index"] == offset
                 and entry["local_index"] == offset-start, "Coordinate is not inside its owned shard.")
            if framework == "trl":
                count = (math.prod(shape)+7)//8
                need([start,end] == [rank*count,min((rank+1)*count,math.prod(shape))], "Wrong ZeRO parameter partition.")
            else:
                per_rank = native_intervals.setdefault((pp,entry["source_name"]),{})
                need(per_rank.setdefault(rank%2,(start,end)) == (start,end),
                     "Native parameter has inconsistent intervals within one rank.")
            need(all(math.isfinite(entry[k]) for k in ("gradient","master_before","master_after","master_delta")),
                 "Nonfinite retained coordinate.")
            need(entry["master_delta"] == entry["master_after"]-entry["master_before"], "Changed master-weight delta.")
            result[key] = entry
    for per_rank in native_intervals.values():
        ordered = [interval for _,interval in sorted(per_rank.items())]
        need(all(left[1] <= right[0] for left,right in zip(ordered,ordered[1:])),
             "Native DP intervals overlap or have reversed ownership.")
    if framework == "trl":
        need(set(subgroups.values()) == set(range(events[0]["captures"])), "Missing DeepSpeed subgroup captures.")
    expected = {(n,c) for n,coords in manifest.items() for c in coords}
    need(set(result) == expected, "Incomplete or unexpected mapped coordinates.")
    return contract, result


def compare(native_events, trl_events, rows, *, dim=DIMENSIONS):
    """Descriptive differences against explicit inputs; no parity verdict.

    Caller independently audits observed_sources vs RUNTIME_PINS, actual-input
    events, scheduler/rank/request joins, collection hashes and checkpoint
    receipts. Gradient values remain unverifiable producer claims here.
    """
    nc, native = assemble(native_events,"megatron",rows,dim=dim)
    tc, trl = assemble(trl_events,"trl",rows,dim=dim)
    need(nc == tc, "Frameworks did not observe the same initial-state contract.")
    differences = []
    for key in sorted(native):
        a,b = native[key],trl[key]
        need(a["master_before"] == b["master_before"], "Framework initial weight coordinates differ.")
        differences.append(dict(name=key[0],coordinate=list(key[1]),native_gradient=a["gradient"],
                                trl_gradient=b["gradient"],trl_minus_native=b["gradient"]-a["gradient"],
                                native_master_delta=a["master_delta"],trl_master_delta=b["master_delta"]))
    return dict(contract=nc,coordinates=differences,exact_selected_gradients=all(e["trl_minus_native"]==0 for e in differences),
                maximum_absolute_gradient_difference=max(abs(e["trl_minus_native"]) for e in differences),
                numerical_parity_qualified=False,gradient_parity_qualified=False,
                master_delta_scope="First Adam updates are largely insensitive to gradient scale; deltas mainly expose sign or epsilon-regime differences.",
                scope="Selected coordinates only; exactness is descriptive, not full-tensor or tolerance-based equivalence. Caller must independently audit collection hashes, runtime receipts and frozen-input evidence.")
