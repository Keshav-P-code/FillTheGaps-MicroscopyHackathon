import csv, sys, collections, statistics as st
rows = list(csv.DictReader(open(sys.argv[1])))
agg = collections.defaultdict(list)
for x in rows:
    if x['method'] in ('lowrank_cmp', 'lowrank_cmp_rw') and not (x['r'] == '2' and x['lam'] in ('0.0', '10.0')): continue
    key = (x['budget'], x['segment'], x['scheme'], x['method'], x['r'], x['W'], x['lam'])
    agg[key].append(float(x['psnr']))
for k in sorted(agg):
    if k[0] in ('0.1', '0.25') and k[2] in ('static', 'shifted', 'random') and (k[3] not in ('lowrank_cmp','lowrank_cmp_rw') or k[5] in ('4','10')):
        v = agg[k]
        print(*k, f"{st.mean(v):.2f}", ' '.join(f"{z:.1f}" for z in v[:12]))
