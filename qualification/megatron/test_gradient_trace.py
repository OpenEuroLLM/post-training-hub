"""CPU analytic observer contracts; fake GPU lifecycles are not GPU qualification."""
import copy
from contextlib import contextmanager
import json
from types import SimpleNamespace as NS

import pytest
import torch

import gradient_trace as g
from test_comparison_control import ROWS

DIM = dict(layers=36,hidden=4,intermediate=6,heads=2,groups=1,head_dim=2,vocab=9)
TOY_ROWS = copy.deepcopy(ROWS)
for row in TOY_ROWS:
    row['tokens'] = [token % DIM['vocab'] for token in row['tokens']]


class Recorder:
    def __init__(self, rank, rows=TOY_ROWS):
        self.rank, self.rows, self.step, self.denominator = rank, rows, 0, 122
        self.sample_ids = [rank]
        self.events = []
    def record(self, kind, **fields):
        self.events.append(dict(kind=kind,step=self.step,**fields))


def analytic():
    """Unequal-row objective, independently differentiated then summed / 122."""
    weights, gradients = {}, {}
    counts = [sum(row['loss_mask'][1:]) for row in ROWS[:8]]
    assert len(set(counts)) > 1 and sum(counts) == 122
    for number,(name,shape) in enumerate(g.canonical_shapes(DIM).items()):
        w = ((torch.arange(torch.tensor(shape).prod()).reshape(shape)%7-3)/8).float().requires_grad_()
        coefficient = (number+1)/512
        pieces = []
        for row,count in enumerate(counts):
            loss = count*coefficient*(row+1)*(w.square()+w).sum()
            pieces.append(torch.autograd.grad(loss,w)[0])
        global_gradient = sum(pieces)/122
        expected = coefficient*sum((i+1)*n for i,n in enumerate(counts))/122*(2*w.detach()+1)
        torch.testing.assert_close(global_gradient,expected,rtol=1e-6,atol=1e-6)
        weights[name] = w.detach().to(torch.bfloat16)
        gradients[name] = global_gradient
    return weights,gradients


@pytest.fixture(scope='module')
def state():
    return analytic()


def native_tensors(values, pp):
    """Independent forward conversion: stack actual Q heads, K, V per group."""
    tensors = {}
    if pp == 0:
        tensors['embedding.word_embeddings.weight'] = values['model.embed_tokens.weight']
    if pp == 3:
        tensors['output_layer.weight'] = values['lm_head.weight']
        tensors['decoder.final_layernorm.weight'] = values['model.norm.weight']
    for local in range(9):
        prefix = f'model.layers.{pp*9+local}.'
        target = f'decoder.layers.{local}.'
        names = {
            'self_attention.linear_qkv.layer_norm_weight':'input_layernorm.weight',
            'mlp.linear_fc1.layer_norm_weight':'post_attention_layernorm.weight',
            'self_attention.q_layernorm.weight':'self_attn.q_norm.weight',
            'self_attention.k_layernorm.weight':'self_attn.k_norm.weight',
            'self_attention.linear_proj.weight':'self_attn.o_proj.weight',
            'mlp.linear_fc2.weight':'mlp.down_proj.weight'}
        for source,name in names.items():
            tensors[target+source] = values[prefix+name]
        q,k,v = [values[prefix+f'self_attn.{part}_proj.weight'].reshape(-1,2,4) for part in 'qkv']
        tensors[target+'self_attention.linear_qkv.weight'] = torch.cat([
            torch.cat((q[2*group:2*group+2],k[group:group+1],v[group:group+1])) for group in range(len(k))]).reshape(-1,4)
        tensors[target+'mlp.linear_fc1.weight'] = torch.cat([values[prefix+'mlp.gate_proj.weight'],values[prefix+'mlp.up_proj.weight']])
    return tensors


class NativeOptimizer:
    def __init__(self, parameters, gradients, dp, scale=1):
        self.model_param_gbuf_map, self.ranges, self.pending = {}, {}, []
        self.grad_scaler = None
        self.config = NS(bf16=True,fp16=False,use_precision_aware_optimizer_no_fp8_or_ds_fp8=False)
        for name,p in parameters:
            split = (p.numel()+1)//2
            start,end = min(dp*split,p.numel()),min((dp+1)*split,p.numel())
            if start == end:
                continue
            self.model_param_gbuf_map[p] = True
            self.ranges[p] = dict(param=NS(start=start,end=end))
            p.main_param = p.detach().reshape(-1)[start:end].float().clone()
            p.main_param_sharded = True
            # Non-owned model regions deliberately contain garbage.
            p.main_grad = torch.full(p.shape,float('nan'))
            self.pending.append((p.main_param,gradients[name].reshape(-1)[start:end]*scale))
        self.prepared = 0
    def _get_model_param_range_map(self,p):
        return self.ranges[p]
    def prepare_grads(self):
        self.prepared += 1
        for main,grad in self.pending:
            main.grad = grad.clone()
        return False
    def step(self):
        assert self.prepare_grads() is False
        for main,_ in self.pending:
            main.grad.mul_(0.1)  # Synthetic clipping; observer must see the preceding values.
            main.add_(main.grad,alpha=-0.01)
        return True


class Chain:
    def __init__(self, child):
        self.chained_optimizers = [child]
    def prepare_grads(self):
        return self.chained_optimizers[0].prepare_grads()
    def step(self):
        assert self.prepare_grads() is False
        for main,_ in self.chained_optimizers[0].pending:
            main.grad.mul_(0.1)
            main.add_(main.grad,alpha=-0.01)


def native_run(state,rank,*,enabled=True,chain=False,scale=1):
    weights,gradients = state
    pp,dp = divmod(rank,2)
    parameters = [(n,torch.nn.Parameter(v.clone())) for n,v in native_tensors(weights,pp).items()]
    model = NS(named_parameters=lambda: parameters,share_embeddings_and_output_weights=False,
               decoder=NS(layers=[NS(layer_number=pp*9+i+1) for i in range(9)]))
    parallel = NS(get_pipeline_model_parallel_rank=lambda: pp,get_data_parallel_rank=lambda: dp,
                  get_data_parallel_group=lambda: NS(size=lambda:2))
    optimizer = NativeOptimizer(parameters,native_tensors(gradients,pp),dp,scale)
    wrapped = Chain(optimizer) if chain else optimizer
    recorder = Recorder(rank)
    recorder.sample_ids = [2*i+dp for i in range(4)]
    trace = g.GradientTrace(recorder,{},dim=DIM)
    if enabled:
        with trace.native_update(wrapped,[NS(module=model)],parallel):
            wrapped.step()
    else:
        wrapped.step()
    return recorder.events, [m.clone() for m,_ in optimizer.pending]


class DeepSpeedOptimizer:
    def __init__(self,parameters,gradients,rank,scale=1):
        self.offload_optimizer = self.swap_optimizer = False
        self.loss_scale = 1
        self.dp_process_group = object()
        self.fp16_groups = [parameters[:200],parameters[200:]]
        self.fp32_partitioned_groups_flat, self.grad_position, self.pending = [],{},[]
        for group_index,group in enumerate(self.fp16_groups):
            parts,grads,offset = [],[],0
            for p in group:
                count = (p.numel()+7)//8
                padded = torch.nn.functional.pad(p.detach().flatten(),(0,count*8-p.numel()))
                p.ds_tensor = padded[rank*count:(rank+1)*count].clone()
                p.ds_shape, p.ds_numel = p.shape,p.numel()
                p.ds_id = id(p)
                self.grad_position[p.ds_id] = group_index,offset,count
                parts.append(p.ds_tensor.float())
                gradient = torch.nn.functional.pad(gradients[p.name_key].flatten(),(0,count*8-p.numel()))
                grads.append(gradient[rank*count:(rank+1)*count]*scale)
                offset += count
            self.fp32_partitioned_groups_flat.append(torch.cat(parts))
            self.pending.append(torch.cat(grads))
    def get_param_id(self,p):
        return p.ds_id
    def unscale_and_clip_grads(self,index,total_norm):
        self.fp32_partitioned_groups_flat[index].grad.mul_(0.1)
    def step(self):
        for index,flat in enumerate(self.fp32_partitioned_groups_flat):
            flat.grad = self.pending[index].clone()
            self.unscale_and_clip_grads(index,1.0)
            flat.add_(flat.grad,alpha=-0.01)
            flat.grad = None  # The observer must retain copies before buffers are released.


def ds_setup(state,rank,scale=1):
    weights,gradients = state
    parameters = []
    for name,w in weights.items():
        p = torch.nn.Parameter(w.clone())
        p.name_key = name
        parameters.append(p)
    optimizer = DeepSpeedOptimizer(parameters,gradients,rank,scale)
    engine = NS(optimizer=optimizer,module=NS(named_parameters=lambda: [(p.name_key,p) for p in parameters]))
    distributed = NS(get_rank=lambda group:rank,get_world_size=lambda group:8)
    return engine,distributed


def ds_run(state,rank,*,enabled=True,scale=1):
    engine,distributed = ds_setup(state,rank,scale)
    recorder = Recorder(rank)
    trace = g.GradientTrace(recorder,{},dim=DIM)
    if enabled:
        with trace.deepspeed_update(engine,distributed):
            engine.optimizer.step()
    else:
        engine.optimizer.step()
    return recorder.events, [m.clone() for m in engine.optimizer.fp32_partitioned_groups_flat]


@pytest.fixture(scope='module')
def traces(state):
    return ([native_run(state,r,chain=r%2==0)[0][0] for r in range(8)],
            [ds_run(state,r)[0][0] for r in range(8)])


def test_all399_tensors_mapped_at_initial_preclip_point_with_analytic_objective(state,traces):
    result = g.compare(*traces,TOY_ROWS,dim=DIM)
    assert result['exact_selected_gradients']
    assert result['gradient_parity_qualified'] is False
    assert len({e['name'] for e in result['coordinates']}) == 399
    for e in result['coordinates']:
        expected = float(state[1][e['name']][tuple(e['coordinate'])])
        assert e['native_gradient'] == e['trl_gradient'] == expected
        assert e['native_master_delta'] == e['trl_master_delta']
    for name in ('model.embed_tokens.weight','lm_head.weight'):
        assert any(e['name'] == name and e['coordinate'][0] == DIM['vocab']-1 for e in result['coordinates'])


@pytest.mark.parametrize('runner',[native_run,ds_run])
def test_observer_leaves_cpu_gradients_and_update_identical_to_no_observer(state,runner):
    for rank in range(8):
        events, observed = runner(state,rank)
        no_events,baseline = runner(state,rank,enabled=False)
        assert events and not no_events
        for a,b in zip(observed,baseline):
            assert torch.equal(a,b)


def test_intentionally_wrong_dp_scaling_is_visible_not_accepted_as_parity(state,traces):
    wrong = [ds_run(state,r,scale=8)[0][0] for r in range(8)]
    result = g.compare(traces[0],wrong,TOY_ROWS,dim=DIM)
    assert not result['exact_selected_gradients']
    assert result['maximum_absolute_gradient_difference'] > 0
    assert not result['gradient_parity_qualified']
    for entry in result['coordinates']:
        assert entry['trl_gradient'] == entry['native_gradient']*8


@pytest.mark.parametrize('fault',['mapping','owner','missing','duplicate','weights','source_index','rank','rows','denominator','manifest','nonfinite','delta','lifecycle','dp_world'])
@pytest.mark.parametrize('framework',['native','trl'])
def test_corrupt_trace_contracts_rejected(traces,fault,framework):
    native,trl = copy.deepcopy(traces)
    subject = native if framework == 'native' else trl
    e = subject[0]['entries'][0]
    if fault == 'mapping':
        e['source_name'] = 'lm_head.weight'
    elif fault == 'owner':
        e['owned_interval'][1] -= 1
    elif fault == 'missing':
        subject[0]['entries'].pop()
    elif fault == 'duplicate':
        subject[0]['entries'].append(e)
    elif fault == 'weights':
        e['master_before'] += 1
    elif fault == 'source_index':
        e['source_flat_index'] += 1
    elif fault == 'rank':
        subject[0]['rank'] = 1
    elif fault == 'rows':
        subject[0]['local_row_indices'] = [1]
    elif fault == 'denominator':
        subject[0]['contract']['global_denominator'] = 124
    elif fault == 'manifest':
        subject[0]['contract']['coordinate_manifest_sha256'] = 'changed'
    elif fault == 'nonfinite':
        e['gradient'] = float('nan')
    elif fault == 'lifecycle':
        subject[0]['lifecycle'] = 'after-clipping'
    elif fault == 'dp_world':
        subject[0]['ownership']['data_parallel_world_size'] = 3
    else:
        e['master_delta'] += 1
    with pytest.raises(ValueError):
        g.compare(native,trl,TOY_ROWS,dim=DIM)


def test_wrong_fused_qkv_and_gate_mapping_detected(traces):
    for name in ['self_attention.linear_qkv.weight','mlp.linear_fc1.weight']:
        native,trl = copy.deepcopy(traces)
        e = next(e for rank in native for e in rank['entries'] if e['source_name'].endswith(name))
        e['source_coordinate'][0] += 2
        with pytest.raises(ValueError,match='Source coordinate'):
            g.compare(native,trl,TOY_ROWS,dim=DIM)


@pytest.mark.parametrize('fault',['empty_tokens','batch','dimensions'])
def test_self_consistent_shrunk_or_changed_contract_is_rejected(traces,fault):
    native,trl = copy.deepcopy(traces)
    for event in native+trl:
        contract = event['contract']
        if fault == 'empty_tokens':
            contract['token_rows'] = []
        elif fault == 'batch':
            contract['batch_sha256'] = 'different-batch-in-both-engines'
        else:
            contract['dimensions'] = {**DIM,'hidden':2}
        contract['coordinate_manifest_sha256'] = g.digest(g.coordinate_manifest(contract['dimensions'],contract['token_rows']))
    with pytest.raises(ValueError,match='expected frozen-input/dimension'):
        g.compare(native,trl,TOY_ROWS,dim=DIM)


def test_production_comparison_rejects_explicit_reduced_fixture(traces):
    with pytest.raises(ValueError,match='expected frozen-input/dimension'):
        g.compare(*traces,TOY_ROWS)
    assert g.expected_contract(TOY_ROWS,DIM)['token_rows'] == list(range(DIM['vocab']))


@pytest.mark.parametrize('fault',['out_of_vocab','negative','bool','empty','too_few'])
def test_invalid_frozen_input_cannot_silently_shrink_coordinates(fault):
    rows = copy.deepcopy(TOY_ROWS)
    if fault == 'out_of_vocab': rows[0]['tokens'][0] = DIM['vocab']
    if fault == 'negative': rows[0]['tokens'][0] = -1
    if fault == 'bool': rows[0]['tokens'][0] = True
    if fault == 'empty':
        for row in rows: row['tokens'] = []
    if fault == 'too_few': rows = rows[:7]
    with pytest.raises(ValueError):
        g.GradientTrace(Recorder(0,rows),{},dim=DIM)
    with pytest.raises(ValueError):
        g.GradientTrace(Recorder(0,ROWS),{},dim=DIM)


@pytest.mark.parametrize('fault',['stage','overlap','within_rank','swapped_dp','captures'])
def test_native_wrong_stage_and_interval_ownership_are_rejected(traces,fault):
    native,trl = copy.deepcopy(traces)
    name = 'embedding.word_embeddings.weight'
    if fault == 'stage':
        for rank in (0,1):
            moved = [e for e in native[rank]['entries'] if e['source_name'] == name]
            native[rank]['entries'] = [e for e in native[rank]['entries'] if e['source_name'] != name]
            native[rank+4]['entries'].extend(moved)
    elif fault == 'swapped_dp':
        shards = [[e for e in native[r]['entries'] if e['source_name'] == name] for r in (0,1)]
        for rank in (0,1):
            native[rank]['entries'] = [e for e in native[rank]['entries'] if e['source_name'] != name]+shards[1-rank]
    elif fault == 'captures':
        native[0]['captures'] = 2
    else:
        entries = [e for e in native[1 if fault == 'overlap' else 0]['entries'] if e['source_name'] == name]
        if fault == 'overlap':
            for entry in entries:
                entry['owned_interval'] = [0,DIM['vocab']*DIM['hidden']]
                entry['local_index'] = entry['source_flat_index']
        else:
            entries[0]['owned_interval'][1] += 1
    with pytest.raises(ValueError):
        g.compare(native,trl,TOY_ROWS,dim=DIM)


@pytest.mark.parametrize('fault',['negative','outside','missing','inconsistent_parameter','inconsistent_count'])
def test_deepspeed_capture_ids_are_bound_to_count_and_parameter(traces,fault):
    native,trl = copy.deepcopy(traces)
    if fault == 'negative': trl[0]['entries'][0]['sub_group_id'] = -1
    if fault == 'outside': trl[0]['entries'][0]['sub_group_id'] = trl[0]['captures']
    if fault == 'inconsistent_parameter': trl[0]['entries'][0]['sub_group_id'] = 1
    if fault == 'inconsistent_count': trl[0]['captures'] += 1
    if fault == 'missing':
        for event in trl:
            event['captures'] += 1
    with pytest.raises(ValueError):
        g.compare(native,trl,TOY_ROWS,dim=DIM)


@pytest.mark.parametrize('fault',['offload','scale','swap','names','count','order','missing','repeat'])
def test_deepspeed_lifecycle_drift_rejected(state,fault):
    engine,distributed = ds_setup(state,0)
    opt = engine.optimizer
    trace = g.GradientTrace(Recorder(0),{},dim=DIM)
    if fault == 'offload': opt.offload_optimizer = True
    if fault == 'scale': opt.loss_scale = 2
    if fault == 'swap': opt.swap_optimizer = True
    if fault == 'names': engine.module.named_parameters = lambda: []
    if fault == 'count':
        key = next(iter(opt.grad_position))
        a,b,c = opt.grad_position[key]
        opt.grad_position[key] = a,b,c+1
    with pytest.raises(ValueError):
        with trace.deepspeed_update(engine,distributed):
            if fault == 'order': opt.unscale_and_clip_grads(1,1)
            elif fault == 'missing': pass
            else:
                opt.step()
                if fault == 'repeat': opt.step()


def test_later_updates_are_not_observed(state):
    rec = Recorder(0)
    rec.step = 1
    trace = g.GradientTrace(rec,{},dim=DIM)
    with trace.native_update(None,None,None),trace.deepspeed_update(None,None):
        pass
    assert not rec.events


def test_full_dimension_gqa_boundary_coordinates():
    assert g.source_coordinate((512,0),'q') == (768,0)
    assert g.source_coordinate((128,0),'k') == (1280,0)
    assert g.source_coordinate((128,0),'v') == (1408,0)
    assert g.source_coordinate((12287,4095),'up') == (24575,4095)
    for name in ['wrong','decoder.layers.40.self_attention.linear_qkv.weight','decoder.layers.0.bad']:
        with pytest.raises(ValueError):
            g.native_mapping(name,{0:0})
    with pytest.raises(ValueError): g.source_coordinate((0,0),'wrong')
    with pytest.raises(ValueError): g.flat_index((4,), (4,))
    trace = g.GradientTrace(Recorder(0,ROWS),{})
    manifest = g.coordinate_manifest(g.DIMENSIONS,trace.token_rows)
    assert set(trace.token_rows) == {token for row in ROWS[:8] for token in row['tokens'][:-1]}
    for name in ('model.embed_tokens.weight','lm_head.weight'):
        assert {c[0] for c in manifest[name]} >= set(trace.token_rows)


def test_runtime_binding_requires_actual_imported_source_hashes(monkeypatch):
    monkeypatch.setattr(g.importlib,'import_module',lambda name:name)
    for framework,pins in g.RUNTIME_PINS.items():
        monkeypatch.setattr(g,'source_pin',lambda name:dict(path=name,sha256=pins[name]))
        sources = {}
        g.bind_runtime_sources(framework,sources)
        assert len(sources) == len(pins)
    monkeypatch.setattr(g,'source_pin',lambda name:dict(path=name,sha256='wrong'))
    with pytest.raises(ValueError,match='runtime source changed'):
        g.bind_runtime_sources('trl',{})


def test_native_does_not_read_frozen_or_unowned_gradient_regions():
    parameters = [('frozen',torch.nn.Parameter(torch.ones(4),requires_grad=False)),
                  ('decoder.layers.0.self_attention.q_layernorm.weight',torch.nn.Parameter(torch.ones(2,dtype=torch.bfloat16)))]
    model = NS(named_parameters=lambda:parameters,share_embeddings_and_output_weights=False,
               decoder=NS(layers=[NS(layer_number=i+1) for i in range(9)]))
    optimizer = NativeOptimizer([],{},0)
    parallel = NS(get_pipeline_model_parallel_rank=lambda:0,get_data_parallel_rank=lambda:0,
                  get_data_parallel_group=lambda:NS(size=lambda:2))
    recorder = Recorder(0)
    trace = g.GradientTrace(recorder,{},dim=DIM)
    with trace.native_update(optimizer,[model],parallel):
        optimizer.step()
    assert recorder.events[0]['entries'] == []


@pytest.mark.parametrize('fault',['scaled','fp16','shape','repeat','skipped','master','layers','tied'])
def test_native_lifecycle_drift_rejected(state,fault):
    weights,gradients = state
    parameters = [(n,torch.nn.Parameter(v.clone())) for n,v in native_tensors(weights,0).items()]
    optimizer = NativeOptimizer(parameters,native_tensors(gradients,0),0)
    model = NS(named_parameters=lambda:parameters,share_embeddings_and_output_weights=False,
               decoder=NS(layers=[NS(layer_number=i+1) for i in range(9)]))
    parallel = NS(get_pipeline_model_parallel_rank=lambda:0,get_data_parallel_rank=lambda:0,
                  get_data_parallel_group=lambda:NS(size=lambda:2))
    if fault == 'scaled': optimizer.grad_scaler = object()
    if fault == 'fp16': optimizer.config.fp16 = True
    if fault == 'shape': parameters[0][1].data = parameters[0][1].data.flatten()
    if fault == 'master': parameters[0][1].main_param = None
    if fault == 'layers': model.decoder.layers[0].layer_number = 2
    if fault == 'tied': model.share_embeddings_and_output_weights = True
    trace = g.GradientTrace(Recorder(0),{},dim=DIM)
    with pytest.raises(ValueError):
        with trace.native_update(optimizer,[model],parallel):
            if fault == 'skipped': pass
            else:
                optimizer.step()
                if fault == 'repeat': optimizer.step()


@pytest.mark.parametrize('framework',['trl','megatron'])
@pytest.mark.parametrize('enabled',[False,True])
def test_explicit_option_reaches_driver_hook_and_default_is_unchanged(tmp_path,monkeypatch,framework,enabled):
    import test_comparison_native as nt
    import test_comparison_trl as tt
    calls = []
    class TraceSpy:
        def __init__(self,recorder,sources):
            assert enabled, 'Default path must never construct GradientTrace'
            self.recorder = recorder
            self.contract = dict(mode=g.MODE,timing_scope=g.TIMING_SCOPE)
        @contextmanager
        def native_update(self,optimizer,models,parallel):
            calls.append(('native',self.recorder.step))
            yield
        @contextmanager
        def deepspeed_update(self,engine,distributed):
            calls.append(('trl',self.recorder.step))
            yield
    module,helper = (tt.t,tt) if framework == 'trl' else (nt.n,nt)
    original_args = helper.args
    def args(path):
        selected = original_args(path)
        if enabled:
            selected.gradient_trace = g.MODE
        return selected
    monkeypatch.setattr(helper,'args',args)
    monkeypatch.setattr(module,'GradientTrace',TraceSpy)
    def bind(observed,sources):
        assert enabled, 'Default path must never bind gradient runtime sources'
        calls.append(('pins',observed))
    monkeypatch.setattr(module,'bind_runtime_sources',bind)
    if framework == 'trl':
        tt.test_run_actual_boundaries_save_and_completion(tmp_path,monkeypatch,0)
        expected_calls = [('pins','trl'),('trl',0),('trl',1)]
    else:
        nt.test_native_run_completion_and_final_checkpoint(tmp_path,monkeypatch,0)
        expected_calls = [('pins','megatron')]+[('native',i) for i in range(4)]
    assert calls == (expected_calls if enabled else [])
    result = json.loads((tmp_path/'out/training-complete.json').read_text())
    if enabled:
        assert result['gradient_trace']['mode'] == g.MODE
        assert result['performance_comparison_qualified'] is False
    else:
        launch = json.loads((tmp_path/'out/rank-0.jsonl').read_text().splitlines()[0])
        for record in (launch,result):
            assert 'gradient_trace' not in record and 'performance_comparison_qualified' not in record
        baseline = ({'trainer','trainer_batch','trainer_count','accelerate_backward','deepspeed_step','rotary','collator',
                     'causal_loss','trl_pad','comparison_trl','comparison_control','deepspeed_optimizer'} if framework == 'trl'
                    else {'native_step','native_pretrain','native_forward','native_scale','native_sampler','comparison_native',
                          'comparison_control','native_low_level_dataset','native_schedule','native_finalize_grads','te_linear',
                          'te_extension','native_entrypoint','native_optimizer'})
        assert set(result['observed_sources']) == baseline
        assert set(launch['observed_sources']) == baseline-({'deepspeed_optimizer'} if framework == 'trl' else {'native_optimizer'})
    assert result['gradient_parity_qualified'] is False
