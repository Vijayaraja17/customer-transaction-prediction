import numpy as np
import pandas as pd
from predictor import load_model,predict_scores,score_frame
m=load_model()
for e in m["examples"]:
    p=predict_scores([e["values"]],m)[0]
    assert abs(p-e["score"])<1e-10
    print(e["name"], round(p,5))
assert m["examples"][0]["score"]<m["threshold"]<m["examples"][1]["score"]
df=pd.DataFrame([e["values"] for e in m["examples"]],columns=m["features"])
r=score_frame(df,m)
assert r.predicted_target.tolist()==[1,0]
for invalid in [np.zeros((1,199)),np.full((1,200),np.nan)]:
    try: predict_scores(invalid,m)
    except ValueError: pass
    else: raise AssertionError("Invalid data accepted")
print("Model and batch tests passed.")
