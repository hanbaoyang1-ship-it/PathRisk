"""OD-conditioned, exact affine residual certificates on a frozen origin DAG."""
from fractions import Fraction
from implicit_dag import Automaton
from precision import D, adjusted, rat, unrat, slope_grid
from model import identity
from traffic_core import require

def split_terms(cert):
    edge, od, patterns = {}, {}, []
    for label, value in cert['terms']:
        if label[0] == 'link':
            edge[label[1]] = int(value)
        elif label[0] == 'od':
            od[label[1], label[2]] = int(value)
        elif label[0] == 'window':
            patterns.append((tuple(label[1:]), int(value)))
        else:
            raise ValueError(label)
    return edge, od, patterns

def od_extrema(g, cert, a, b):
    """Two-sided DP: retain exact min/max per (vertex, AC state, target mask).
    At each reachable positive OD terminal extract a separate min/max.
    A terminal may also be a transit vertex if the frozen DAG allows it.
    """
    edge, od, patterns = split_terms(cert)
    ac = Automaton(patterns)
    den = int(cert['den'])
    ext = {}
    states = transitions = 0
    for i, origin, terms, order, adj, _ in g.groups['full']:
        tab = {origin: {(0, 0): (0, 0)}}
        for u in order:
            cur = tab.pop(u, {})
            states += len(cur)
            for (s, mask), (lo, hi) in cur.items():
                if u in terms:
                    offset = od.get((i, u), 0) - den * (mask == 3)
                    key = (i, u)
                    l, h = lo + offset, hi + offset
                    old = ext.get(key)
                    ext[key] = (l, h) if old is None else (min(old[0], l), max(old[1], h))
                for e, v in adj.get(u, ()):
                    transitions += 1
                    ns, reward = ac.step(s, e)
                    nm = mask | (1 if e == a else 0) | (2 if e == b else 0)
                    val = edge.get(e, 0) + reward
                    dst = tab.setdefault(v, {})
                    key = (ns, nm)
                    x, y = lo + val, hi + val
                    old = dst.get(key)
                    dst[key] = (x, y) if old is None else (min(old[0], x), max(old[1], y))
        require(not tab, 'incomplete topological traversal')
    return ext, dict(states=states, transitions=transitions, automaton_states=len(ac.child))

def signed_od_max(g, cert, a, b, c, shortest, k, side):
    """Independent replay, using the original (not adjusted) certificate.
    Directly propagate max [sign*D*h(p) - k*E(p)] separately for each side.
    Used only by --verify-only; no dependency on od_extrema or adjusted().
    """
    sign = 1 if side == 'pos' else -1
    edge, od, patterns = split_terms(cert)
    ac = Automaton([(pat, sign * D * coef) for pat, coef in patterns])
    e_cost = [sign * D * edge.get(e, 0) - k * cost for e, cost in enumerate(c)]
    den = cert['den']
    scores = {}
    for i, origin, terms, order, adj, _ in g.groups['full']:
        layers = {origin: {(0, 0): 0}}
        for u in order:
            layer = layers.pop(u, {})
            for (state, bits), prefix in layer.items():
                if u in terms:
                    key = (i, u)
                    value = prefix + sign * D * (od.get(key, 0) - den * (bits == 3)) + k * shortest[key]
                    if key not in scores or value > scores[key]:
                        scores[key] = value
                for e, v in adj.get(u, ()):
                    nxt, win = ac.step(state, e)
                    new_bits = bits | (1 if e == a else 0) | (2 if e == b else 0)
                    candidate = prefix + e_cost[e] + win
                    next_layer = layers.setdefault(v, {})
                    key = (nxt, new_bits)
                    if key not in next_layer or candidate > next_layer[key]:
                        next_layer[key] = candidate
        require(not layers, 'incomplete independent traversal')
    return scores

def od_weights(n, q):
    return {(i, int(j)): int(q[o, j]) for i, o in enumerate(n.origins)
            for j in q[o].nonzero()[0]}

def exact_components(scores, weights, den, k, S, Q):
    """Nonnegative intercept per OD, weighted by its exact observed demand.
    All sums and bounds are integers/Fractions; no floating-point LP involved.
    """
    require(scores.keys() == weights.keys(), 'OD terminal coverage mismatch')
    rho_max = max(0, max(scores.values()))
    positives = sorted((i, j, int(weights[i, j]), int(r)) for (i, j), r in scores.items() if r > 0)
    affected_q = sum(q for _, _, q, _ in positives)
    weighted_rho = sum(q * r for _, _, q, r in positives)
    gap = Fraction(100 * k * S, D * den * Q)
    glob = Fraction(100 * rho_max, D * den)
    local = Fraction(100 * weighted_rho, D * den * Q)
    require(local <= glob, 'OD intercept dominance failed')
    # Save the exact digest of the clipped OD vector (including its zero entries
    # implicitly through the fixed weights). Top contributors aid interpretation.
    top = sorted(positives, key=lambda x: (-x[2]*x[3], x[0], x[1]))[:5]
    return dict(k=k, max_score=str(max(scores.values())), rho_max=str(rho_max),
                weighted_rho=str(weighted_rho), positive_od_count=len(positives),
                positive_od_demand=str(affected_q), positive_od_share=rat(Fraction(affected_q, Q)),
                rho_sha=identity(positives),
                top_ods=[dict(origin_index=i, destination_index=j, q=str(q), rho=str(r),
                              contribution_pp=rat(Fraction(100*q*r,D*den*Q))) for i,j,q,r in top],
                global_intercept=rat(glob), od_intercept=rat(local), gap=rat(gap),
                global_bound=rat(glob+gap), od_bound=rat(local+gap))

def total(pos, neg, mode, threshold):
    intercept = unrat(pos[mode+'_intercept']) + unrat(neg[mode+'_intercept'])
    gap = unrat(pos['gap']) + unrat(neg['gap'])
    raw = intercept + gap
    upper = min(Fraction(100), raw)
    status = 'exact_zero' if upper == 0 else ('certified_below_threshold' if upper < threshold else 'not_resolved_at_threshold')
    return dict(upper=rat(upper), unclipped_upper=rat(raw), intercept=rat(intercept), gap=rat(gap),
                k_pos=pos['k'], k_neg=neg['k'], conclusion=status)

def select(sides, donor, threshold):
    methods = {}
    for mode in ('global','od'):
        fixed = {}
        best = {}
        for side in ('pos','neg'):
            rows = sides[side]
            fixed[side] = next(r for r in rows if r['k']==donor[side])
            best[side] = min(rows,key=lambda r:(unrat(r[mode+'_bound']),r['k']))
        methods[mode+'_fixed'] = total(fixed['pos'],fixed['neg'],mode,threshold)
        methods[mode+'_adaptive'] = total(best['pos'],best['neg'],mode,threshold)
    ub = lambda name: unrat(methods[name]['upper'])
    require(ub('od_fixed') <= ub('global_fixed') and ub('od_adaptive') <= ub('global_adaptive')
            and ub('od_adaptive') <= ub('od_fixed') and ub('global_adaptive') <= ub('global_fixed'),
            'paired dominance failed')
    return methods

def evaluate(g, c, shortest, S, Q, weights, record, prior, threshold):
    cert = record['certificate']
    a,b,den = record['a'],record['b'],cert['den']
    sides = {}
    for side in ('pos','neg'):
        rows = []
        old_grid = {r['k']:r for r in prior['sides'][side]['grid']}
        for k in slope_grid(record['slopes'][side]):
            ext, dp = od_extrema(g,adjusted(cert,c,shortest,k,side),a,b)
            lo = min(v[0] for v in ext.values())
            hi = max(v[1] for v in ext.values())
            # Recover Stage7A's global extrema from the same OD DP. Full grid
            # reproduction preserves the matched 2x2 experiment, not just a
            # comparison with the winner picked in an earlier run.
            old = old_grid[k]
            require(old['status']=='certified' and lo==old['dp']['minimum'] and hi==old['dp']['maximum'],
                    'Stage7A extrema mismatch')
            scores = {ij: v[1] if side=='pos' else -v[0] for ij,v in ext.items()}
            row = exact_components(scores,weights,den,k,S,Q)
            require(row['global_bound']==old['bound'] and row['global_intercept']==old['intercept'],
                    'Stage7A global bound mismatch')
            row['dp'] = dict(dp,minimum=str(lo),maximum=str(hi))
            rows.append(row)
        sides[side] = rows
    methods = select(sides,record['slopes'],threshold)
    require(methods['global_fixed']['upper']==prior['fixed']['upper'] and
            methods['global_adaptive']['upper']==prior['adaptive']['upper'],
            'Stage7A selected global bound mismatch')
    return dict(pair_id=record['pair_id'],a=a,b=b,donor_slopes=record['slopes'],
                methods=methods,sides=sides,dp_calls=sum(map(len,sides.values())))

def verify_pair(g,c,shortest,S,Q,weights,record,prior,saved,threshold):
    """Recalculate every proposal with the independent signed DP.
    Re-select both sides from the exact replay, not a saved floating winner.
    """
    require((saved['pair_id'],saved['a'],saved['b'])==(record['pair_id'],record['a'],record['b']),
            'target mismatch')
    cert=record['certificate']
    sides={}
    for side in ('pos','neg'):
        ks=slope_grid(record['slopes'][side])
        old_grid={row['k']:row for row in prior['sides'][side]['grid']}
        require([row['k'] for row in saved['sides'][side]]==ks,'grid mismatch')
        rows=[]
        for k,old in zip(ks,saved['sides'][side]):
            score=signed_od_max(g,cert,record['a'],record['b'],c,shortest,k,side)
            new=exact_components(score,weights,cert['den'],k,S,Q)
            require(new=={key:old[key] for key in new}, 'independent OD proof mismatch')
            require(new['global_bound']==old_grid[k]['bound'], 'global control mismatch')
            rows.append(new)
        sides[side]=rows
    require(select(sides,record['slopes'],threshold)==saved['methods'],'selection mismatch')
    return sum(map(len,sides.values()))
