from io import BytesIO
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from engine import FACTORS, X, Y


def pdf(result):
    buf = BytesIO()
    c = Canvas(buf,pagesize=(595,842))
    navy,teal = '#142e43','#087466'
    def line(y,s,size=10,bold=False,x=36,color=navy):
        c.setFillColor(HexColor(color))
        c.setFont('Helvetica-Bold' if bold else 'Helvetica',size)
        c.drawString(x,y,str(s))
    def table(y,offsets,headers,rows):
        for i,row in enumerate([headers]+rows):
            c.setFillColor(HexColor('#deeeed' if not i else '#f3f6f9' if i%2 else '#ffffff'))
            c.rect(35,y-i*20-6,525,20,fill=1,stroke=0)
            for x,v in zip(offsets,row):
                line(y-i*20,v,9,i==0,x)
    c.setTitle('CompositeAI | '+result['source'])
    c.setFillColor(HexColor(navy))
    c.rect(0,735,595,107,fill=1,stroke=0)
    line(804,'CompositeAI    /    '+result['source'],12,True,color='#8ae3d2')
    line(761,'Laminate prediction report',23,True,color='#ffffff')
    a,b,s = result['setting'].values()
    line(707,f'{s}   /   {a}% NaOH solution   /   {b}% silane by dry fibre mass',13,True)
    line(688,'J = jute, C = carbon. Moisture is mass gain at equilibrium or the end of conditioning.')
    line(654,'01    Predictions and grouped cross-validation',13,True,color=teal)
    rows = result['estimates']
    table(630,[41,148,259,321,384,443,506],['Model','Response','Estimate','P90 error','MAE','RMSE','R2'],
          [[r['model'],r['response'],*[f'{r[k]:.2f}' if r[k]!=None else 'n/a'
            for k in ['prediction','error90','mae','rmse','r2']]] for r in rows])
    line(522,'Strength in MPa, moisture in %. Errors use the same units. R2 is dimensionless.')
    line(505,'P90 is the 90th percentile of absolute out-of-fold errors, not a calibrated prediction interval.')
    line(469,'02    Factor importance',13,True,color=teal)
    table(445,[41,155,281,365,442],['Model','Response',*FACTORS],
          [[r['model'],r['response'],*[f'{v:.3f}' for v in r['importance'].values()]] for r in rows])
    line(338,'Increase in held-out MAE after shuffling each factor 20 times. Negative values suggest instability.')
    line(302,'03    Top treatment candidates',13,True,color=teal)
    line(281,f"{result['model']}   /   Strength weight {result['strength_weight']}%   /   {len(result['ranking'])} eligible combinations")
    table(257,[41,117,190,270,375,487],['NaOH %','Silane %','Stack','Strength MPa','Moisture %','Score'],
          [[*[r[k] for k in X],*[f'{r[k]:.2f}' for k in Y+['score']]] for r in result['ranking'][:5]])
    if not result['ranking']:
        line(230,'No eligible settings. Review the approval flags and predicted values.')
    line(130,'Score weights scaled strength and inverse moisture across eligible settings. Higher is better.')
    line(110,'54 panel means, 27 settings, 5 folds grouped by combination. Final fits use all panels.')
    line(89,'Demo rankings use invented data. Uploaded rankings require user approval for each setting.')
    line(53,'Research use only. Independent validation is required before engineering use.',11,True,color=teal)
    c.save()
    return buf.getvalue()
