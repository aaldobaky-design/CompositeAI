"""Panel-level modelling shared by Streamlit and FastAPI."""
from itertools import product
from io import BytesIO
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import r2_score

STACK = ['JCCJ','CJJC','CCJJ']
GRID = list(product([4,6,8],[3,4,6],STACK))
X = ['naoh_pct','silane_pct','stack']
Y = ['flexural_mpa','moisture_pct']
LABEL = ['Flexural strength','Moisture absorption']
UNIT = ['MPa','%']
MODELS = ['Quadratic regression','Random Forest']
FACTORS = ['NaOH','Silane','Stacking sequence']


def template():
    return pd.DataFrame([[f'S{STACK.index(s)+1}N{a}SI{b}R{r}',a,b,s,None,None,0]
                         for s in STACK for a,b,t in GRID if s==t for r in (1,2)],
                        columns=['panel_id',*X,*Y,'approved'])


def demo():
    df = template()
    rng = np.random.default_rng(76)
    a,b = df.naoh_pct-6,df.silane_pct-4
    df[Y[0]] = (df['stack'].map(dict(zip(STACK,[165,301,223]))) - 6*a*a - 4*b*b
                + 5*b + 2*a*b + rng.normal(0,9,len(df))).round(2)
    df[Y[1]] = (df['stack'].map(dict(zip(STACK,[4.7,3.7,4.1]))) + .09*a*a
                - .24*b + .08*a + rng.normal(0,.13,len(df))).round(3)
    return df


def read_data(raw):
    try:
        df = pd.read_csv(BytesIO(raw),dtype={'panel_id':str})
    except (ValueError,UnicodeError) as exc:
        raise ValueError('Use a UTF-8 CSV exported from the template.') from exc
    base = template()
    if set(df.columns)!=set(base.columns) or len(df)!=54:
        raise ValueError('Use all 54 rows and the original template columns.')
    df = df.sort_values('panel_id').reset_index(drop=True)
    for col in X[:2]+Y+['approved']:
        df[col] = pd.to_numeric(df[col],errors='coerce')
        if not np.isfinite(df[col]).all():
            raise ValueError(f'Fill every {col} value with a finite number.')
    if not (df[['panel_id',*X]]==base[['panel_id',*X]]).all().all():
        raise ValueError('Check panel IDs and factor settings against the template.')
    if (df[Y[0]]<=0).any() or (df[Y[1]]<0).any():
        raise ValueError('Strength must be positive and moisture nonnegative.')
    if not df.approved.isin([0,1]).all() or df.groupby(X).approved.nunique().max()!=1:
        raise ValueError('Use the same approval flag (0 or 1) for both panels per setting.')
    return df


def features(rows):
    a,b,s = map(np.asarray,zip(*rows))
    return np.column_stack(((a.astype(float)-6)/2,b.astype(float)-4,s=='CJJC',s=='CCJJ'))


def quadratic(x):
    # Remove redundant indicator squares and the impossible indicator product.
    return PolynomialFeatures(2,include_bias=False).fit_transform(x)[:,:11]


def analyse(df, synthetic=True):
    rows = list(df[X].itertuples(index=False,name=None))
    x,y,z = features(rows),df[Y].to_numpy(float),features(GRID)
    groups = np.array([GRID.index(row) for row in rows])
    folds = list(GroupKFold(5,shuffle=True,random_state=19).split(x,y,groups))
    results = []
    for m,name in enumerate(MODELS):
        transform = quadratic if m==0 else np.asarray
        for j,target in enumerate(LABEL):
            def fit(idx):
                model = LinearRegression() if m==0 else RandomForestRegressor(
                    n_estimators=100,random_state=41,min_samples_leaf=2)
                return model.fit(transform(x[idx]),y[idx,j])
            cv = np.zeros(len(x))
            importance = np.zeros(3)
            rng = np.random.default_rng(51)
            for train,test in folds:
                model = fit(train)
                v = x[test]
                cv[test] = model.predict(transform(v))
                baseline = np.abs(cv[test]-y[test,j]).sum()
                blocks = []
                for col in [0,1,slice(2,4)]:
                    for _ in range(20):
                        w = v.copy()
                        w[:,col] = rng.permutation(v[:,col])
                        blocks.append(w)
                pred = model.predict(transform(np.vstack(blocks))).reshape(3,20,-1)
                importance += np.abs(pred-y[test,j]).sum(axis=2).mean(axis=1)-baseline
            errors = np.abs(cv-y[:,j])
            results.append(dict(model=name,response=target,unit=UNIT[j],
                mae=float(errors.mean()),rmse=float(np.sqrt(np.mean(errors**2))),
                r2=float(r2_score(y[:,j],cv)) if np.ptp(y[:,j]) else None,
                error90=float(np.quantile(errors,.9,method='higher')),
                importance=dict(zip(FACTORS,(importance/len(x)).tolist())),
                values=fit(slice(None)).predict(transform(z)).tolist()))
    approved = [i for i in range(len(GRID)) if df.approved.to_numpy()[groups==i].all()]
    return dict(source='SYNTHETIC DEMO' if synthetic else 'UPLOADED PANELS',
                results=results, eligible=list(range(27)) if synthetic else approved)


def evaluate(run,setting,weight=50,model=MODELS[0]):
    i = GRID.index(tuple(setting))
    selected = [{**{k:v for k,v in r.items() if k!='values'},'prediction':r['values'][i]}
                for r in run['results']]
    a,b = [np.array(r['values']) for r in run['results'] if r['model']==model]
    valid = [k for k in run['eligible'] if a[k]>0 and b[k]>=0]
    ranking = []
    if valid:
        def norm(v):
            return (v-v.min())/(np.ptp(v) or 1)
        scores = weight*norm(a[valid])+(100-weight)*norm(-b[valid])
        for k,score in zip(valid,scores):
            ranking.append(dict(zip([*X,*Y,'score'],[*GRID[k],float(a[k]),float(b[k]),float(score)])))
        ranking.sort(key=lambda row:-row['score'])
    return dict(source=run['source'],setting=dict(zip(X,setting)),model=model,
                strength_weight=weight,estimates=selected,ranking=ranking)
