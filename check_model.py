import pickle, os, sys
p = 'food_delivery_time_model.pkl'
print('exists:', os.path.exists(p))
if os.path.exists(p):
    try:
        pickle.load(open(p,'rb'))
        print('loaded: ok')
    except Exception as e:
        print('loaded: error', e)
else:
    print('file not found')
