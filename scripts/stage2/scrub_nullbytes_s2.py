#!/usr/bin/env python3
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq

S2_DIR = Path('/shared_silo/scratch/jonathan.burdge/oellm-posttrain/data/full_scale/stage2_mixes')
MSG_STRUCT = pa.struct([
    ('role', pa.large_string()),
    ('content', pa.large_string()),
    ('function_calls', pa.large_string()),
    ('functions', pa.large_string()),
])

def clean_s(s):
    if s is None:
        return None
    return s.replace('\x00', '') if '\x00' in s else s

for p in sorted(S2_DIR.glob('s2_*.parquet')):
    tbl = pq.read_table(p)
    fixed_msgs = 0
    fixed_tools = 0
    tools_out = []
    for t in tbl['tools'].to_pylist():
        ct = clean_s(t)
        if ct != t:
            fixed_tools += 1
        tools_out.append(ct)
    msgs_out = []
    for convo in tbl['messages'].to_pylist():
        nc = []
        changed = False
        for m in (convo or []):
            r = clean_s(m.get('role') or '')
            c = clean_s(m.get('content') or '')
            fc = clean_s(m.get('function_calls'))
            fn = clean_s(m.get('functions'))
            if r != m.get('role') or c != m.get('content') or fc != m.get('function_calls') or fn != m.get('functions'):
                changed = True
            nc.append({'role': r, 'content': c, 'function_calls': fc, 'functions': fn})
        if changed:
            fixed_msgs += 1
        msgs_out.append(nc)
    if fixed_msgs > 0 or fixed_tools > 0:
        new_tbl = pa.table({
            'id': tbl['id'],
            'source': tbl['source'],
            'lang': tbl['lang'],
            'n_tokens': tbl['n_tokens'],
            'tools': pa.array(tools_out, type=pa.large_string()),
            'messages': pa.array(msgs_out, type=pa.large_list(MSG_STRUCT)),
        })
        tmp = p.with_suffix('.tmp.parquet')
        pq.write_table(new_tbl, tmp, compression='zstd')
        tmp.replace(p)
        print(f'{p.name}: scrubbed null bytes in {fixed_msgs} convos, {fixed_tools} tools', flush=True)
    else:
        print(f'{p.name}: clean (0 null bytes)', flush=True)
