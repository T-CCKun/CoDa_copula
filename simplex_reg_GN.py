# -*- coding: utf-8 -*-
"""
Created on Wed Nov  2 14:47:57 2022

@author: Eric LIU
"""

import time
import pandas as pd
import numpy as np
from scipy.integrate import quad 
from scipy.special import gamma
#from  tqdm import tqdm
from scipy.optimize import brentq
np.set_printoptions(precision=4)  

######################one-sample likelihood#################
def simplexreg_likelihood(y,x,pra):#pra:beta and si2
    ga=pra[0:pra.shape[0]-1]
    si2=pra[-1]
    mu=np.exp(x.dot(ga))/(1+np.exp(x.dot(ga)))
    dymu=(y-mu)**2/(y*(1-y)*mu**2*(1-mu)**2)
    return 1/np.sqrt(2*np.pi*si2*(y*(1-y))**3)*np.exp(-0.5/si2*dymu)
#########cdf#########################
def simplex_cdf(y,x,pra):
    int1=quad(lambda y: simplexreg_likelihood(y,x,pra),0,y)
    return int1[0]

# def simplex_cdf(y, x, pra):
#     """
#     稳健的simplex分布累积分布函数
#     参数完全对应原始simplexreg_likelihood函数
#
#     参数:
#     y: 累积分布函数的自变量 (0 < y < 1)
#     x: 协变量向量，与pra[:-1]长度相同
#     pra: 参数向量 [ga, si2]，其中ga长度与x相同，si2是最后一个元素
#
#     返回:
#     cdf: 累积分布函数值
#     """
#     # 1. 基本参数检查
#     if y <= 0:
#         return 0.0
#     if y >= 1:
#         return 1.0
#
#     # 2. 提取参数
#     n_params = len(pra)
#     ga = pra[:n_params - 1]  # 回归系数
#     si2 = pra[-1]  # 方差参数
#
#     # 确保si2为正
#     if si2 <= 0:
#         si2 = 1e-10
#
#     # 3. 计算mu (通过logistic变换)
#     # 注意: x应该是向量，ga也是向量，点积得到标量
#     linear_predictor = np.dot(x, ga)
#
#     # 避免数值溢出
#     linear_predictor = np.clip(linear_predictor, -50, 50)
#     mu = np.exp(linear_predictor) / (1 + np.exp(linear_predictor))
#
#     # 确保mu在(0,1)内
#     mu = np.clip(mu, 1e-10, 1 - 1e-10)
#
#     # 4. 定义PDF函数 (与simplexreg_likelihood完全一致)
#     def pdf_func(t):
#         # 保护t值
#         t_clipped = np.clip(t, 1e-15, 1 - 1e-15)
#
#         # 计算中间量
#         dymu = (t_clipped - mu) ** 2
#         denominator = t_clipped * (1 - t_clipped) * mu ** 2 * (1 - mu) ** 2
#
#         # 避免分母为0
#         if denominator <= 0:
#             return 0.0
#
#         exponent = -0.5 / si2 * dymu / denominator
#         exponent = np.clip(exponent, -100, 100)
#
#         # 计算PDF (与simplexreg_likelihood完全一致)
#         pdf = 1 / np.sqrt(2 * np.pi * si2 * (t_clipped * (1 - t_clipped)) ** 3)
#         pdf *= np.exp(exponent)
#
#         # 处理数值问题
#         if not np.isfinite(pdf):
#             return 0.0
#
#         return pdf
#
#     # 5. 计算积分
#     try:
#         # 对于接近边界的y，使用更小的容差
#         if y < 0.01 or y > 0.99:
#             epsabs = epsrel = 1e-12
#         else:
#             epsabs = epsrel = 1e-8
#
#         # 计算CDF
#         result, _ = quad(pdf_func, 0, y,
#                          epsabs=epsabs,
#                          epsrel=epsrel,
#                          limit=100)
#
#         # 确保结果在[0,1]范围内
#         return np.clip(result, 0.0, 1.0)
#
#     except Exception as e:
#         # 如果quad失败，使用数值积分作为后备
#         return _numerical_cdf(y, mu, si2)
#
#
# def _numerical_cdf(y, mu, si2, n_points=1000):
#     """
#     数值积分后备方法
#
#     参数:
#     y: 积分上限
#     mu: 均值参数
#     si2: 方差参数
#     n_points: 积分点数
#
#     返回:
#     cdf的数值近似
#     """
#     if y <= 1e-15:
#         return 0.0
#
#     # 创建积分网格
#     if y < 0.01:
#         # 对于接近0的y，使用对数等间距网格
#         t_grid = np.logspace(-15, np.log10(y), n_points)
#     elif y > 0.99:
#         # 对于接近1的y，处理方式类似
#         t_grid = 1 - np.logspace(-15, np.log10(1 - y), n_points)
#     else:
#         # 对于中间的y，使用均匀网格
#         t_grid = np.linspace(1e-15, y, n_points)
#
#     # 确保网格点在(0,1)内
#     t_grid = np.clip(t_grid, 1e-15, 1 - 1e-15)
#
#     # 计算PDF值 (向量化)
#     dymu = (t_grid - mu) ** 2
#     denominator = t_grid * (1 - t_grid) * mu ** 2 * (1 - mu) ** 2
#
#     # 避免除零
#     valid = denominator > 0
#     if not np.any(valid):
#         return 0.0
#
#     t_valid = t_grid[valid]
#     denominator_valid = denominator[valid]
#
#     exponent = -0.5 / si2 * dymu[valid] / denominator_valid
#     exponent = np.clip(exponent, -100, 100)
#
#     pdf = 1 / np.sqrt(2 * np.pi * si2 * (t_valid * (1 - t_valid)) ** 3)
#     pdf *= np.exp(exponent)
#
#     # 梯形法则积分
#     if len(t_valid) < 2:
#         return 0.0
#
#     cdf = np.trapz(pdf, t_valid)
#     return np.clip(cdf, 0.0, 1.0)


from pynverse import inversefunc
n=1
x1=np.ones(shape=(1,n))
x2=np.array(np.random.binomial(1,0.5,n))
x3=np.array(np.random.uniform(0,5,n))
x=np.vstack((x1,x2,x3)).T
pra=np.array([1.5,1,-0.5,2])
p=0.2
def simplex_q(p,x,pra):
    f=(lambda y: simplex_cdf(y,x,pra))
    re=inversefunc(f,y_values=p,domain=(0,1))
    while(re>=1 or re<=0):
        re=inversefunc(f,y_values=p,domain=(0,1))
    return re

# def simplex_q(p, x, pra, max_iter=100, tol=1e-8):
#     """simplex分布的分位数函数，使用二分法确保稳定性"""
#
#     # 确保p在(0,1)内
#     p_clipped = np.clip(p, 1e-10, 1 - 1e-10)
#
#     # 定义目标函数：CDF(y) - p = 0
#     def target_func(y):
#         return simplex_cdf(y, x, pra) - p_clipped
#
#     # 检查端点
#     y_low, y_high = 1e-10, 1 - 1e-10
#     f_low = target_func(y_low)
#     f_high = target_func(y_high)
#
#     # 如果端点函数值同号，使用更保守的方法
#     if f_low * f_high > 0:
#         # 函数在端点处可能没有变号，使用线性插值
#         if f_low > 0:
#             return y_low
#         elif f_high < 0:
#             return y_high
#         else:
#             # 尝试使用中点
#             return 0.5
#
#     try:
#         # 使用brentq方法（结合二分法、割线法和反二次插值）
#         result = brentq(target_func, y_low, y_high, maxiter=max_iter, xtol=tol)
#         return np.clip(result, 1e-10, 1 - 1e-10)
#     except Exception as e:
#         print(f"Warning: brentq failed for p={p}, x={x}, pra={pra}: {e}")
#
#         # 退回到简单的二分法
#         low, high = y_low, y_high
#         for i in range(max_iter):
#             mid = (low + high) / 2
#             f_mid = target_func(mid)
#
#             if abs(f_mid) < tol:
#                 return np.clip(mid, 1e-10, 1 - 1e-10)
#
#             if f_mid * f_low < 0:
#                 high = mid
#                 f_high = f_mid
#             else:
#                 low = mid
#                 f_low = f_mid
#
#         # 返回最后的中点
#         return np.clip((low + high) / 2, 1e-10, 1 - 1e-10)
#
############scroe function#################################
def simplexreg_score(y,x,pra):#based one one-sample log-likelihood
    ga=pra[0:pra.shape[0]-1]
    si2=pra[-1]
    mu=np.exp(x.dot(ga))/(1+np.exp(x.dot(ga)))
    dymu=(y-mu)**2/(y*(1-y)*mu**2*(1-mu)**2)
    ###下面表达式通过符号计算得到
    ddymu=(2*mu - 2*y)/(mu**2*y*(1 - mu)**2*(1 - y)) + 2*(-mu + y)**2/(mu**2*y*(1 - mu)**3*(1 - y)) - 2*(-mu + y)**2/(mu**3*y*(1 - mu)**2*(1 - y))
    dmu=mu*(1-mu)
    dmu_beta=x###chain rule
    sf1=-0.5/si2*ddymu*dmu*dmu_beta.squeeze()
    #for si2
    sf2=-0.5/si2+0.5/si2**2*dymu.squeeze()
    return np.hstack((sf1,sf2))
#######Gauss-Newtown FOR BETA REG##########################################

# from sympy import *
# mu = symbols('mu')
# y = symbols('y')
# re=((y-mu)**2/(y*(1-y)*mu**2*(1-mu)**2)).diff(mu)

def Simplexreg_mle_GN(y,x,pra0,e):
    n=len(y)
    Q=np.sum(np.array(list(map(lambda j:np.log(simplexreg_likelihood(y[j],x[j,:],pra0)),range(n)))))
    t=1
    pra=pra0
    err=10
    j=0
    while(err>e and j<500):
        j+=1
        g=np.array(list(map(lambda j:simplexreg_score(y[j],x[j,:],pra),range(n))))
        gradients=np.sum(g,axis=0)
        H=(g.T).dot(g)
        in_H=np.linalg.inv(H)
        pra=pra+t*in_H.dot(gradients.T)
        Q_new=np.sum(np.array(list(map(lambda j:np.log(simplexreg_likelihood(y[j],x[j,:],pra)),range(n)))))
        if Q>Q_new:
            t=t*0.5
        err=np.abs(Q-Q_new)
        #print(err)
        #print(pra)
        Q=Q_new
    return pra,err,j
###########sampling#####################  
def rIG(epsilon, Tau):
## generating random number from inverse-gaussian dist'n
     z = np.random.chisquare(1, 1)
     ss= np.sqrt(4*epsilon*z/Tau+(epsilon*z)**2)
     z1= epsilon + (epsilon**2) * Tau * z / 2 - (epsilon * Tau / 2) * ss
     u1= np.random.uniform(0,1,1)
     xxx=z1
     if u1>(epsilon / (epsilon + z1)):
         xxx = (epsilon**2) / z1
     return(xxx)      

def rMIG(epsilon, Tau, mu):
## generating random number from inverse-gaussian mixture dist'n
     x1 = rIG(epsilon, Tau)
     x2 = np.random.chisquare(1, 1)    
     x3 = x2 * Tau * (epsilon**2)
     u2 = np.random.uniform(0,1,1)
     xx = x1
     if u2 < mu:
         xx = x1 + x3 
     return(xx)

def rsim(n, mu, sig2):
## generating random number from simplex dist'n 
## by transformation from inverse-gaussian mixture dist'n
     #Sigma <- sig**2
     epsilon = mu / (1 - mu)
     Tau = sig2* ((1 - mu)**2)
     yy =np.zeros(shape=(n,))
     for i in range(0,n):
         x = rMIG(epsilon, Tau, mu)
         yy[i] = x / (1 + x)
     return(yy)
 
def sampling_simplex_reg(pra,x,n):
    re=[]
    for i in range(n):
        x1=np.array(x[i,:]).squeeze()
        ga=pra[0:pra.shape[0]-1]
        si2=pra[-1]
        mu=np.exp(x1.dot(ga))/(1+np.exp(x1.dot(ga)))
        re.append(rsim(1, mu, si2))
    return re

# n=1000
# #np.random.seed(1)  
# pra=np.array([1.5,1,-0.5,2])
# x1=np.ones(shape=(1,n))
# x2=np.array(np.random.binomial(1,0.5,n))
# x3=np.array(np.random.uniform(0,5,n))
# x=np.vstack((x1,x2,x3)).T
# sample=sampling_simplex_reg(pra,x,n)
# y=np.array(sample).squeeze()
# pra0=np.array([1,1,-0.8,1])
# e=0.000001
# # pra0=np.array([-0.07,-0.05,0.1,	0.05,2.3])
# # pra0=np.array([-2.7969,-0.22,0.53,	0.22,2.3])
# # pra0=np.array([0.0756,-0.0077,0.0561,	0.0425,2.2])
# start = time.time()
# re=Simplexreg_mle_GN(y,x,pra0,e)
# end = time.time()
# end-start
# print(re)
