"""Bounded cross-example optimization. Test split is opened only in report mode."""
import json
from pathlib import Path
import sys
import numpy as np
from .rgb import ask
from .timing import BASE, CHANNELS, metric


def scores(x,p):
    y = metric(x,p)
    return .5 + .5*np.sign(y)


def evaluate(x,p):
    return float(scores(x,p).mean())


def summary(x):
    return dict(channels=CHANNELS,
                lag_win_rates=(.5+.5*np.sign(x[:,2:7])).mean(0).round(3).tolist(),
                lag_mean_contrasts=x[:,2:7].mean(0).round(3).tolist())


def prompt(x,parent,history):
    failed = x[metric(x,parent)<=0]
    return """Improve a dance-video timing reward and its search procedure. Positive = original music beats
give stronger motion response than intervening half beats. Labels are noisy, not ground truth.
Only development statistics follow. Rows correspond to lags -2,-1,0,1,2 frames at 16 fps.
Positive lag = motion after the beat. Columns follow channels. stop = negative speed,
turn = acceleration magnitude. All are clipped standardized signals. Radius averages lags around center.
Propose exactly 4 different policies, some sparse, some combined. Also propose how to mutate the strongest
policy for the next generation. Return a JSON object with keys policies (list of four objects, each with
weights: ten nonnegative numbers in channel order, nonzero sum, lag: integer -2..2, radius: integer 0..2),
operator (object with noise: 0.01..0.35, move_probability: 0..1, guidance: short string for next optimizer),
reason (short English string). Do not execute code. Maximize win rate, avoid redundant correlated features.
""" + json.dumps(dict(dev=summary(x), failures=summary(failed) if len(failed) else None,
                     incumbent=parent, past=history))


def mutate(p,op,rng):
    w = np.asarray(p['weights'],dtype=float)
    w = np.maximum(0,w/w.sum()+rng.normal(0,op['noise'],10))
    def vary(k,lo,hi):
        d = int(rng.choice([-1,1])) if rng.random()<op['move_probability'] else 0
        return min(hi,max(lo,p[k]+d))
    return dict(weights=w.tolist() if w.sum() else p['weights'],
                lag=vary('lag',-2,2),radius=vary('radius',0,2))


def search(root, method, seed=91):
    x = np.load(root/'dev.npy')
    cal = np.load(root/'cal.npy')
    rng = np.random.default_rng(seed)
    p = BASE
    init = dict(noise=.09,move_probability=.45,guidance='Explore independent body regions')
    op = init
    history = []
    for g in range(4):
        if method=='agent':
            proposal = ask(prompt(x,p,history),root/f'round-{g}.json',temperature=.45)
            hand = proposal['policies']
            new = proposal['operator']
            if not (len(hand)==4 and .01<=new['noise']<=.35 and 0<=new['move_probability']<=1
                    and isinstance(new['guidance'],str)):
                raise ValueError('Invalid proposal')
        else:
            hand = [dict(weights=rng.dirichlet(np.ones(10)*.25).tolist(),
                         lag=int(rng.integers(-2,3)),radius=int(rng.integers(3))) for _ in range(4)]
            new = init
        pool = hand + [mutate(p,op,rng) for _ in range(8)]
        rates = [evaluate(x,q) for q in pool]
        i = int(np.argmax(rates))
        best = pool[i]
        # Calibration scores and examples never enter optimizer context.
        accept = rates[i]>evaluate(x,p) and evaluate(cal,best)>evaluate(cal,p)
        if accept:
            p,op = best,new
        history.append(dict(round=g, winner=best, dev=rates[i], origin='proposal' if i<4 else 'mutation',
                            accepted=accept, parent_next=p, operator_next=op))
    return dict(policy=p, history=history, dev=evaluate(x,p), cal=evaluate(cal,p))


def fit(root):
    x = np.load(root/'dev.npy')
    options = [dict(weights=w.tolist(),lag=k,radius=0)
               for k in range(-2,3) for w in np.eye(10)]
    models = dict(stop=dict(policy=BASE),
                  single_dev=dict(policy=max(options,key=lambda p:evaluate(x,p))),
                  random_search=search(root,'random'),agent=search(root,'agent'))
    (root/'frozen.json').write_text(json.dumps(models,indent=2))
    for k,v in models.items():
        print(k,v.get('dev'),v.get('cal'),[h['accepted'] for h in v.get('history',[])])


def report(root):
    models = json.loads((root/'frozen.json').read_text())
    x = np.load(root/'test.npy')
    results = {}
    rng = np.random.default_rng(2027)
    samples = rng.integers(len(x),size=(10000,len(x)))
    for name,m in models.items():
        y = scores(x,m['policy'])
        delta = scores(x,models['agent']['policy'])-y
        results[name] = dict(n=len(y), wins=int((y==1).sum()), ties=int((y==.5).sum()),
                             rate=y.mean(), agent_minus_rate=delta.mean(),
                             paired_ci95=np.quantile(delta[samples].mean(1),[.025,.975]).tolist())
    (root/'test.json').write_text(json.dumps(results,indent=2))
    print(json.dumps(results))


def extra(root):
    # Exploratory baselines added after the first evaluation. Never used for model selection.
    x = np.load(root/'test.npy')
    rules = {f'equal_accel_{lag}':dict(weights=[0]*3+[1]*3+[0]*4,lag=lag,radius=0)
             for lag in (0,1)}
    res = {k:evaluate(x,p) for k,p in rules.items()}
    p = json.loads((root/'frozen.json').read_text())['agent']['policy']
    rates = [evaluate(x,search(root,'random',seed)['policy']) for seed in range(100)]
    diff = scores(x,p)-scores(x,rules['equal_accel_1'])
    idx = np.random.default_rng(2027).integers(len(x),size=(10000,len(x)))
    res.update(random_mean=np.mean(rates),random_median=np.median(rates),
               random_max=max(rates),random_min=min(rates),
               random_meet_or_beat_agent=sum(y>=evaluate(x,p) for y in rates),
               vs_equal_accel_1_ci95=np.quantile(diff[idx].mean(1),[.025,.975]).tolist())
    (root/'extra.json').write_text(json.dumps(res,indent=2))
    print(res)


if __name__=='__main__':
    if sys.argv[1] == "retrieve":
        from .retrieval import pilot
        pilot(*sys.argv[2:])
    elif sys.argv[1] == "controls":
        from .rgb import controls
        controls(*sys.argv[2:])
    else:
        {"fit":fit,"report":report,"extra":extra}[sys.argv[1]](Path(sys.argv[2]))
