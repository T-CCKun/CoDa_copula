#!/usr/bin/python3.12
# -*- coding: utf-8 -*-
# @Time    : 2025/1/23 14:43
# @Author  : 陈财锟
# @Email   : 15992982745@163.com
# @File    : Ex_gaussian_cop.py
# @Software: PyCharm

import warnings
warnings.filterwarnings('ignore')
import pandas as pd
import numpy as np
import beta_reg_GN as bg
import pig_reg_GN as pg
import simplex_reg_GN as sg
from scipy.integrate import quad
from scipy.integrate import quad_vec
from scipy.stats import norm
import time
np.set_printoptions(precision=4)

#####gaussian copula density#######
###import cdf values of margins and covariance matrix######

def gaussiancop_pdf(cdf, Om):
    d = len(cdf)
    q = norm.ppf(cdf)
    Om1 = np.linalg.det(Om) ** -0.5
    invOm = np.linalg.inv(Om)
    return Om1 * np.exp(-0.5 * q.dot(invOm - np.eye(d)).dot(q))


##############需要定义每个维度的边际##################
def joint_density(y, x, pra1, pra2, Om):  # (eq:2.3)
    #################
    cdf = np.array([bg.beta_cdf(y[0], x, pra1), pg.pig_cdf(y[1], x, pra2)/pg.pig_cdf(1, x, pra2)])
    #####################
    c = gaussiancop_pdf(cdf, Om)
    ##################################
    pdf1 = bg.betareg_likelihood(y[0], x, pra1)
    pdf2 = pg.pigreg_likelihood(y[1], x, pra2)
    ###################################
    return c * pdf1 * pdf2


####one sample,derivative log gaussian copula of theta#########计算最慢######
##############需要定义每个维度的边际##################
def copula_reg_scor_theta(y, x, pra1, pra2, Om):  # (eqn:3.5)
    cdf = np.array([bg.beta_cdf(y[0], x, pra1), pg.pig_cdf(y[1], x, pra2)/pg.pig_cdf(1, x, pra2)])
    d = len(cdf)
    ######score for l_c_theta######################
    q = norm.ppf(cdf)
    invOm = np.linalg.inv(Om)
    a = np.eye(d) - invOm
    q_theta0 = norm.pdf(q)
    #####find partial_q_theta####
    p1 = quad_vec(lambda t: bg.betareg_likelihood(t, x, pra1) * bg.betareg_score(t, x, pra1), 0, y[0])[0]
    p2 = quad_vec(lambda t: pg.partial_pigreg(t, x, pra2), 0, y[1])[0]
    intp = np.array([p1, p2]).T
    q_theta = intp / q_theta0  ###每一列对应每个边际的协变量
    Omq = a.dot(q)
    l_c_theta = (q_theta * Omq).flatten('F')
    return l_c_theta


####one sample,derivative log gaussian copula of Omiga###############

def copula_reg_scor_Omiga(y, x, q, Om):
    invOm = np.linalg.inv(Om)
    q = np.mat(q).T
    re = -0.5 * invOm + 0.5 * invOm.dot(q).dot(q.T).dot(invOm)
    return re


##############需要定义每个维度的边际##################
def MLE_Om0(y, x, pra1, pra2):  #####for one sample
    cdf = np.array([bg.beta_cdf(y[0], x, pra1), pg.pig_cdf(y[1], x, pra2)/pg.pig_cdf(1, x, pra2)])
    q = norm.ppf(cdf)
    q = np.mat(q).T
    return q
    # return q.dot(q.T)
#

def MLE_Om(y, x, pra1, pra2):  #######加入标准化
    n = len(y[:, 0])
    q = np.array(list(map(lambda j: MLE_Om0(y[j, :], x[j, :], pra1, pra2), range(n))))
    q = ( q-np.mean(q,axis=0))/np.std(q,axis=0)
    q = np.mat(q).T
    return np.array(q.dot(q.T)/n)

    # o = np.array(list(map(lambda j: MLE_Om0(y[j, :], x[j, :], pra1, pra2), range(n))))  ###算的慢
    # sumo = np.sum(o, axis=0)
    # return sumo / n

####one sample,total score function of theta###############
##############需要定义每个维度的边际##################
def l_score_reg_theta(y, x, pra1, pra2, Om):  # (eqn:3.4)
    c = copula_reg_scor_theta(y, x, pra1, pra2, Om)
    b1 = bg.betareg_score(y[0], x, pra1)
    b2 = pg.pigreg_q_score(y[1], x, pra2)
    return c + np.hstack((b1, b2))


def PGC_reg_mle_GN(y, x, pra10, pra20, Om0, e):
    n = len(y[:, 0])
    d = x.shape[1] + 1
    Q = np.sum(
        np.array(list(map(lambda j: np.log(joint_density(y[j, :], x[j, :], pra10, pra20, Om0)), range(n)))))
    print(Q)
    t = 1
    pra1 = pra10
    pra2 = pra20
    pra = np.hstack((pra1, pra2))
    Om = Om0
    err = 10
    j = 0
    while (err > e and j < 250):
        j += 1
        g = np.array(list(map(lambda j: l_score_reg_theta(y[j, :], x[j, :], pra1, pra2, Om), range(n))))
        gradients = np.sum(g, axis=0)
        H = (g.T).dot(g)
        in_H = np.linalg.inv(H)
        pra_new = pra + t * in_H.dot(gradients.T)
        pra1 = pra_new[:d]
        pra2 = pra_new[d:2 * d]
        Om_new = MLE_Om(y, x, pra1, pra2)
        Q_new = np.sum(
            np.array(list(map(lambda j: np.log(joint_density(y[j, :], x[j, :], pra1, pra2, Om_new)), range(n)))))
        if Q > Q_new:
            t = t * 0.5
        if np.abs(Q_new) >= Q:
            err = np.abs(Q - Q_new)/np.abs(Q)
        else:
            err = np.abs(Q - Q_new)/np.abs(Q)
        Q = Q_new
        pra = pra_new
        Om = Om_new
        print(Q, pra, Om)
    return pra, Om, err, j, Q


#
# data = pd.read_csv("tili_dat.csv")
# column_name = data.columns
#
# y = np.array(data[['CA_subco','MG_subco', 'K_subco', 'N_subco']])


data = pd.read_csv("NPK_env.csv")
column_name = data.columns
y = np.array(data[['K_co', 'N_sub']])

x0 = np.array(data[["X0"]]).flatten()
x1 = np.array(data[["EVI"]]).flatten()
x2 = np.array(data[["NDMI"]]).flatten()
x3 = np.array(data[["GDD_lg"]]).flatten()
x = np.array((x0,x1,x2,x3)).T


#
beta10 = (np.linalg.inv((x.T).dot(x)).dot(x.T)).dot(y[:,0]/(1-y[:,0]))
beta20 = (np.linalg.inv((x.T).dot(x)).dot(x.T)).dot(y[:,1]/(1-y[:,1]))


pra10 = np.array([1.1540e+00,  6.8245e-01, -5.4230e-02, -6.9909e-01,  5.1120e+01])
pra20 = np.array([ -4.0664e+00,1.5592e-01, -1.8106e+00,  2.6457e+00,  7.1072e+01])

#
# import statsmodels.api as sm
# from scipy import stats
# stats.kendalltau(y[:,1], y[:,2])[0]
#
Om0 = np.array([[ 1.    ,  -0.3327],
        [ -0.3327,  1.    ]])
PGC_reg_mle_GN(y, x, pra10, pra20, Om0, 0.01)

###########################result#############################################
"""
851.9541880997489 [-1.3835 -0.2704 -0.3751  0.3641 73.3101  1.6663  0.576  -0.7892  0.2786
 78.6496] [[ 1.    -0.353]
 [-0.353  1.   ]]
Out[16]: 
(array([-1.3835, -0.2704, -0.3751,  0.3641, 73.3101,  1.6663,  0.576 ,
        -0.7892,  0.2786, 78.6496]),
 array([[ 1.   , -0.353],
        [-0.353,  1.   ]]),
 0.00843039913334843,
 18)
"""
##############################################################################

#############bootstrap#################################
######################################################
####generate u from Gaussian coupla#########################

def sample_u(Om):  ####sample size=1
    d = len(Om)
    A = np.linalg.cholesky(Om)
    z = np.random.multivariate_normal(mean=np.zeros(d), cov=np.eye(d), size=1).T
    x = A.T.dot(z)
    return norm.cdf(x).squeeze()


##############需要定义每个维度的边际##################
def sample_Gau_cop0(x, pra, Om):  # sample size=1
    d = len(x) + 1
    pra1 = pra[:d]
    pra2 = pra[d:2 * d]
    u = sample_u(Om)
    y1 = bg.beta_q(u[0], x, pra1)
    y2 = pg.pig_q(u[1], x, pra2)
    return np.hstack((y1, y2))


def sample_Gau_cop(x, pra, Om, n):
    re = []
    for i in range(n):
        x0 = np.array(x[i, :])
        re.append(sample_Gau_cop0(x0, pra, Om))
    return np.array(re)
##########################################################

from  tqdm import tqdm
pra=PGC_reg_mle_GN(y, x, pra10, pra20, Om0, 0.01)[0]
Om=PGC_reg_mle_GN(y, x, pra10, pra20, Om0, 0.01)[1]####given the true value
n=171########sample size
G=300
e=0.01###估计精度
dim=len(Om)
np.random.seed(6)

pra0=np.hstack((pra10, pra20))####starting value




######存储计算结果#####################
th_hat=np.zeros(shape=(G,len(pra)))################回归系数
Om_hat=np.zeros(shape=(G,len(Om),len(Om)))#############协方差矩阵
it=np.zeros(shape=(G,1))##############迭代次数
err=np.zeros(shape=(G,1))##################误差
Q=np.zeros(shape=(G,1))##################误差
for i in tqdm(range(0,G)):
    y=sample_Gau_cop(x,pra,Om,n)
    Om0=MLE_Om(y,x,pra10,pra20)
    re=PGC_reg_mle_GN(y,x,pra10,pra20,Om0,e)
    while(np.isnan(re[0]).any()==True or np.isnan(re[1]).any()==True):
        y=sample_Gau_cop(x,pra,Om,n)
        Om0=MLE_Om(y,x,pra10,pra20)
        re=PGC_reg_mle_GN(y,x,pra10,pra20,Om0,e)
    th_hat[i,:]=re[0]
    Om_hat[i,:,:]=re[1]
    err[i]=re[2]
    it[i]=re[3]
    Q[i] = re[4]

np.savetxt('thttttt.csv', Om_hat.reshape(300,4), delimiter = ',')



############## quasi r2##################
def tvar(y):
    t1 = np.var(np.log(y[:,0]/y[:,1]))
    t2 = np.var(np.log(y[:,0]/y[:,2]))
    t3 = np.var(np.log(y[:,1]/y[:,2]))
    tovar = (t1 + t2 + t3)/3
    return tovar


z = np.array(data[['K_co', 'N_co', 'P_co']])




def totvar(z,x,pra):  ##TCCM 模型的伪r方
    tovar = tvar(z)
    n = len(x)
    d = len(x[0, :])
    prab1 = pra[0:d + 1]
    prab2 = pra[d + 1:2 * (d + 1)]
    y_hat = []
    i=0
    while (i<n):
        ys1 = np.exp(x[i,:].dot(prab1[0:-1]))/(1+np.exp(x[i,:].dot(prab1[0:-1])))
        ys2 = np.exp(x[i,:].dot(prab2[0:-1]))/(1+np.exp(x[i,:].dot(prab2[0:-1])))
        yh1 = ys1
        yh2 = ys2 * (1-yh1)
        yh3 = 1-yh1-yh2
        y_hat.append(np.hstack((yh1, yh2, yh3)))
        i = i+1
        #print(len(y_hat))
    y_hat = np.array(y_hat)
    tovar_hat = tvar(y_hat)
    totvar = tovar_hat/tovar
    return totvar, y_hat
totvar, y_hat_cop = totvar(z,x,pra)
import seaborn as sns
sns.pairplot(data=pd.DataFrame(y_hat_cop), ).fig.set_dpi(150)  ##散点图，但是太丑了

np.savetxt('ycophat.csv', y_hat_cop, delimiter = ',')








