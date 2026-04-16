from math import sqrt

def z_test(mean_a, mean_b, var_a, var_b, n_a, n_b):
    z=(mean_b-mean_a)/sqrt(var_a/n_a + var_b/n_b)
    return {'z_score': z}
