from fastapi import FastAPI
import time
app=FastAPI()

@app.get('/recommend')
def recommend(user_id:int, k:int=10):
    t=time.time()
    items=list(range(k))
    return {'user_id': user_id, 'items': items, 'latency_ms': round((time.time()-t)*1000, 3)}
