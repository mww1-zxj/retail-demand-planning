import json, os
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEEK0="2009-12-07"; N_WEEKS=104; TRAIN_END=78; VAL_END=91  # weeks [0,78) train [78,91) val [91,104) test
LT_BASE=4; RP=1; H_BASE=5; H_MAX=7  # V4: max forecast horizon 7
SEED=42
NON_PRODUCT={"POST","DOT","M","AMAZONFEE","BANK CHARGES","PADS","CRUK","C2","D","S","ADJUST","TEST001","TEST002"}
def load_cfg():
    p=os.path.join(ROOT,"config.json")
    return json.load(open(p)) if os.path.exists(p) else {}
