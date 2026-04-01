import numpy as np


def cost_asian(s1, s2, K=1.5):
    S1=np.array(s1); S2=np.array(s2)
    sigma= (S1+S2)/2 
    result=np.maximum(sigma-K,0)
    result.tolist()
    return result

def cost_quad(s1, s2):
 
    return (s1 + s2)**3

def cost_max(s1, s2, K=1.5):
    S1=np.array(s1); S2=np.array(s2)
    result = np.maximum(np.maximum(S1, S2)-K, 0)
    return result.tolist()

def cost_barrier_option(s1, s2, K=1.5, B=3.0):
    S1=np.array(s1); S2=np.array(s2)
    max_S = np.maximum(S1, S2)
    result = np.where(max_S > B, 0 , np.maximum(max_S - K, 0))
    return result.tolist()  

def cost(s1, s2, K=1.5):
    S1=np.array(s1); S2=np.array(s2)

    return np.maximum(S2-K, 0)
def cost_abs(s1, s2):
    return np.abs(s1 - s2)      

