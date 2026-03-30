#!/usr/bin/python3.12
# -*- coding: utf-8 -*-
# @Time    : 2025/2/1 19:29
# @Author  : 陈财锟
# @Email   : 15992982745@163.com
# @File    : Ex_gaussian_cop_2.py
# @Software: PyCharm
import math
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
def joint_density(y, x, pra1, pra2, pra3, Om):  # (eq:2.3)
    #################
    cdf = np.array([bg.beta_cdf(y[0], x, pra1), bg.beta_cdf(y[1], x, pra2), bg.beta_cdf(y[2], x, pra3)])
    #####################
    c = gaussiancop_pdf(cdf, Om)
    ##################################
    pdf1 = bg.betareg_likelihood(y[0], x, pra1)
    pdf2 = bg.betareg_likelihood(y[1], x, pra2)
    pdf3 = bg.betareg_likelihood(y[2], x, pra3)
    ###################################
    return c * pdf1 * pdf2 * pdf3


####one sample,derivative log gaussian copula of theta#########计算最慢######
##############需要定义每个维度的边际##################
def copula_reg_scor_theta(y, x, pra1, pra2, pra3, Om):  # (eqn:3.5)
    cdf = np.array([bg.beta_cdf(y[0], x, pra1), bg.beta_cdf(y[1], x, pra2), bg.beta_cdf(y[2], x, pra3)])
    d = len(cdf)
    ######score for l_c_theta######################
    q = norm.ppf(cdf)
    invOm = np.linalg.inv(Om)
    a = np.eye(d) - invOm
    q_theta0 = norm.pdf(q)
    #####find partial_q_theta####
    p1 = quad_vec(lambda t: bg.betareg_likelihood(t, x, pra1) * bg.betareg_score(t, x, pra1), 0, y[0])[0]
    p2 = quad_vec(lambda t: bg.betareg_likelihood(t, x, pra2) * bg.betareg_score(t, x, pra2), 0, y[1])[0]
    # p3 = quad_vec(lambda t: pg.partial_pigreg(t, x, pra3), 0, y[2])[0]
    p3 = quad_vec(lambda t: bg.betareg_likelihood(t, x, pra3) * bg.betareg_score(t, x, pra3), 0, y[2])[0]
    # p1=np.array(list(map(lambda k:quad(lambda t: bg.betareg_likelihood(t,x,prab)*bg.betareg_score(t,x,prab)[k],0,y[0])[0],range(len(prab)))))
    # p2=np.array(list(map(lambda k:quad(lambda t: pg.partial_pigreg(t,x,prap)[k],0,y[1])[0],range(len(prap)))))
    # p2 = quad_vec(lambda t: pg.partial_pigreg(t, x, prap), 0, y[1])[0]
    # p3 = quad_vec(lambda t: sg.simplexreg_likelihood(t, x, pras) * sg.simplexreg_score(t, x, pras), 0, y[2])[0]
    # p3=np.array(list(map(lambda k:quad(lambda t: sg.simplexreg_likelihood(t,x,pras)*sg.simplexreg_score(t,x,pras)[k],0,y[2])[0],range(len(pras)))))
    intp = np.array([p1, p2, p3]).T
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
def MLE_Om0(y, x, pra1, pra2, pra3):  #####for one sample
    cdf = np.array([bg.beta_cdf(y[0], x, pra1), bg.beta_cdf(y[1], x, pra2), bg.beta_cdf(y[2], x, pra3)])
    q = norm.ppf(cdf)
    q = np.mat(q).T
    return q
    # return q.dot(q.T)


def MLE_Om(y, x, pra1, pra2, pra3):  #######加入标准化
    n = len(y[:, 0])
    q = np.array(list(map(lambda j: MLE_Om0(y[j, :], x[j, :], pra1, pra2, pra3), range(n))))
    q = ( q-np.mean(q,axis=0))/np.std(q,axis=0)
    q = np.mat(q).T
    return np.array(q.dot(q.T)/n)

    # o = np.array(list(map(lambda j: MLE_Om0(y[j, :], x[j, :], pra1, pra2, pra3,pra4), range(n))))  ###算的慢
    # sumo = np.sum(o, axis=0)
    # return sumo / n

####one sample,total score function of theta###############
##############需要定义每个维度的边际##################
def l_score_reg_theta(y, x, pra1, pra2, pra3, Om):  # (eqn:3.4)
    c = copula_reg_scor_theta(y, x, pra1, pra2, pra3, Om)
    b1 = bg.betareg_score(y[0], x, pra1)
    b2 = bg.betareg_score(y[1], x, pra2)
    b3 = bg.betareg_score(y[2], x, pra3)
    return c + np.hstack((b1, b2, b3))


def PGC_reg_mle_GN(y, x, pra10, pra20, pra30, Om0, e):
    n = len(y[:, 0])
    d = x.shape[1] + 1
    Q = np.sum(
        np.array(list(map(lambda j: np.log(joint_density(y[j, :], x[j, :], pra10, pra20, pra30, Om0)), range(n)))))
    # print(Q)
    t = 0.3
    pra1 = pra10
    pra2 = pra20
    pra3 = pra30
    pra = np.hstack((pra1, pra2, pra3))
    Om = Om0
    err = 10
    j = 0
    while (err > e and j < 250):
        j += 1
        g = np.array(list(map(lambda j: l_score_reg_theta(y[j, :], x[j, :], pra1, pra2, pra3, Om), range(n))))
        gradients = np.sum(g, axis=0)
        H = (g.T).dot(g)
        in_H = np.linalg.inv(H)
        pra_new = pra + t * in_H.dot(gradients.T)
        pra1 = pra_new[:d]
        pra2 = pra_new[d:2 * d]
        pra3 = pra_new[2 * d:3 * d]
        Om_new = MLE_Om(y, x, pra1, pra2, pra3)
        Q_new = np.sum(
            np.array(list(map(lambda j: np.log(joint_density(y[j, :], x[j, :], pra1, pra2, pra3, Om_new)), range(n)))))
        if np.isnan(Q_new).any()==True:
            pra_new = pra
            Q_new = Q
            Om_new = Om
        if Q > Q_new:
            t = t * 0.5
        if np.abs(Q_new) >= Q:
            err = np.abs(Q - Q_new)
        else:
            err = np.abs(Q - Q_new)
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


data = pd.read_csv("wlNKP11.csv")
column_name = data.columns
y = np.array(data[['K_subco', 'Ca_subco', 'P_subco']])

x0 = np.array(data[["x0"]]).flatten()
x1 = np.array(data[["EVI"]]).flatten()
x2 = np.array(data[["NDMI"]]).flatten()
x3 = np.array(data[["GDD_lg"]]).flatten()
x = np.array((x0,x1,x2,x3)).T


#
beta10 = (np.linalg.inv((x.T).dot(x)).dot(x.T)).dot(y[:,0]/(1-y[:,0]))
beta20 = (np.linalg.inv((x.T).dot(x)).dot(x.T)).dot(y[:,1]/(1-y[:,1]))
beta30 = (np.linalg.inv((x.T).dot(x)).dot(x.T)).dot(y[:,2]/(1-y[:,2]))

pra10 = np.array([2.4399,   0.3689,   0.3658,  -1.1458, 120.7327])
pra20 = np.array([-2.1764,  0.5153,  -0.9935,   1.1163, 5.4489])  ##density -> infty
pra30 = np.array([2.319 ,   0.6372,  1.6299,  -1.2643,  87.2185])
#
# import statsmodels.api as sm
# from scipy import stats
# stats.kendalltau(y[:,0], y[:,1])[0]
#
Om0 = np.array([[ 1.   ,  -0.5898,  0.428 ],
 [-0.5898,  1.   ,  -0.3596],
 [ 0.428,  -0.3596, 1.    ]])
PGC_reg_mle_GN(y, x, pra10, pra20, pra30, Om0, 0.01)


###############################################################################
pra100 = np.array([1.1173e+00,  8.8248e-01, -2.5535e-01, -4.0792e-01,  16])
pra200 = np.array([3.1504e+00,  9.7212e-02,  1.1485e-01, -1.3166e+00,  66])
pra300 = np.array([-2.5019e+00,  3.1592e-01, -8.5122e-01,  1.2390e+00,  52.5])
pra400 = np.array([2.1563e+00,  4.1532e-01,  1.6082e+00, -1.1615e+00,  33])

Om00 = np.array([[ 1.    ,  0.3893, -0.1519,  0.0657],
        [ 0.3893,  1.    , -0.5547,  0.3057],
        [-0.1519, -0.5547,  1.    , -0.2979],
        [ 0.0657,  0.3057, -0.2979,  1.    ]])

PGC_reg_mle_GN(y, x, pra100, pra200, pra300, Om0, 0.01)

"""
Out: 
(array([ 1.0093e+00,  2.9412e-02, -7.0684e-02,  1.6265e+02,  
         2.2784e-01,  6.7217e-01, -2.9381e-01,  9.1719e+01,
         4.3506e-01, -1.1689e+00,  3.7658e-01,  1.3593e+02,
         7.9617e-01,  1.8337e+00, -4.8970e-01,  6.6169e+01]),  #pra
 array([[ 1.    ,  0.3938, -0.2092,  0.116 ],
        [ 0.3938,  1.    , -0.6187,  0.381 ],
        [-0.2092, -0.6187,  1.    , -0.3743],
        [ 0.116 ,  0.381 , -0.3743,  1.    ]]),  #Om
 err = 0.004525643149637684,
 it_j = 5
 Q_loglikelihood = 1351.1381525016495)
"""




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
    pra3 = pra[2 * d:3 * d]
    u = sample_u(Om)
    y1 = bg.beta_q(u[0], x, pra1)
    y2 = bg.beta_q(u[1], x, pra2)
    y3 = bg.beta_q(u[2], x, pra3)
    return np.hstack((y1, y2, y3))


def sample_Gau_cop(x, pra, Om, n):
    re = []
    for i in range(n):
        x0 = np.array(x[i, :])
        re.append(sample_Gau_cop0(x0, pra, Om))
    return np.array(re)
##########################################################

from  tqdm import tqdm
pra=PGC_reg_mle_GN(y, x, pra10, pra20, pra30, Om0, 0.01)[0]
Om=PGC_reg_mle_GN(y, x, pra10, pra20, pra30, Om0, 0.01)[1]####given the true value
n=167########sample size
G=300
e=0.01###估计精度
dim=len(Om)
np.random.seed(6)

pra0=np.hstack((pra10, pra20, pra30))####starting value




######存储计算结果#####################
th_hat=np.zeros(shape=(G,len(pra)))################回归系数
Om_hat=np.zeros(shape=(G,len(Om),len(Om)))#############协方差矩阵
it=np.zeros(shape=(G,1))##############迭代次数
err=np.zeros(shape=(G,1))##################误差
Q=np.zeros(shape=(G,1))##################误差
for i in tqdm(range(0,G)):
    y=sample_Gau_cop(x,pra,Om,n)
    prab10=bg.Betareg_mle_GN(y[:,0],x,pra10,e)[0]
    prab20=bg.Betareg_mle_GN(y[:,1],x,pra10,e)[0]
    prab30=bg.Betareg_mle_GN(y[:,2],x,pra10,e)[0]
    Om0=MLE_Om(y,x,pra10,pra20,pra30)
    re=PGC_reg_mle_GN(y,x,pra10,pra20,pra30,Om0,e)
    while(np.isnan(re[0]).any()==True or np.isnan(re[1]).any()==True):
        y=sample_Gau_cop(x,pra,Om,n)
        prab10=bg.Betareg_mle_GN(y[:,0],x,pra10,e)[0]
        prab20=bg.Betareg_mle_GN(y[:,1],x,pra10,e)[0]
        prab30=bg.Betareg_mle_GN(y[:,2],x,pra10,e)[0]
        Om0=MLE_Om(y,x,pra10,pra20,pra30)
        re=PGC_reg_mle_GN(y,x,pra10,pra20,pra30,Om0,e)
    th_hat[i,:]=re[0]
    Om_hat[i,:,:]=re[1]
    err[i]=re[2]
    it[i]=re[3]
    Q[i] = re[4]


############## quasi r2##################
def tvar(y):
    t1 = np.var(np.log(y[:,0]/y[:,1]))
    t2 = np.var(np.log(y[:,0]/y[:,2]))
    t3 = np.var(np.log(y[:,1]/y[:,2]))
    t4 = np.var(np.log(y[:,0]/y[:,3]))
    t5 = np.var(np.log(y[:, 1] / y[:, 3]))
    t6 = np.var(np.log(y[:, 2] / y[:, 3]))
    tovar = (t1 + t2 + t3 + t4 + t5 + t6)/6
    return tovar


z = np.array(data[['P_CO', 'K_CO', 'MG_CO', 'CA_CO']])




def totvar(z,x,pra):  ##TCCM 模型的伪r方
    tovar = tvar(z)
    n = len(x)
    d = len(x[0, :])
    prab1 = pra[0:d + 1]
    prab2 = pra[d + 1:2 * (d + 1)]
    prab3 = pra[2 * (d + 1):3 * (d + 1)]
    y_hat = []
    i=0
    while (i<n):
        ys1 = np.exp(x[i,:].dot(prab1[0:-1]))/(1+np.exp(x[i,:].dot(prab1[0:-1])))
        ys2 = np.exp(x[i,:].dot(prab2[0:-1]))/(1+np.exp(x[i,:].dot(prab2[0:-1])))
        ys3 = np.exp(x[i,:].dot(prab3[0:-1]))/(1+np.exp(x[i,:].dot(prab3[0:-1])))
        yh1 = ys1
        yh2 = ys2 * (1-yh1)
        yh3 = ys3 * (1-yh1-yh2)
        yh4 = 1-yh1-yh2-yh3
        y_hat.append(np.hstack((yh1, yh2, yh3,yh4)))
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





########## R^2 of clr method ###############
prac1 = np.array([1.3323,0.1076,1.0123,-0.9486])
prac2 = np.array([1.6007,0.38616,-0.00704,-0.38894])
prac3 = np.array([-1.3579,-0.6455,-0.4585,0.4426])
prac4 = np.array([-1.5745,0.1517,-0.5467,0.8949])
n = len(x)
y_hat = []
i=0
while (i<n):
    ys1 = x[i,:].dot(prac1)
    ys2 = x[i,:].dot(prac2)
    ys3 = x[i, :].dot(prac3)
    ys4 = x[i, :].dot(prac4)
    co1 = np.exp((3*ys1 + ys2 + ys3 + ys4)/2)
    co2 = np.exp((ys1 + 3 * ys2 + ys3 + ys4) / 2)
    co3 = np.exp((ys1 + ys2 + 3 * ys3 + ys4) / 2)
    co4 = np.exp((ys1 + ys2 + ys3 + 3 * ys4) / 2)
    y_hat.append(np.hstack((co1, co2, co3, co4)))
    i = i + 1
y_hat = np.array(y_hat).reshape(n,4)

sns.pairplot(data=pd.DataFrame(y_hat), ).fig.set_dpi(150)

np.savetxt('ylorhat.csv', y_hat, delimiter = ',')




t1 = np.var(y_hat[:,0]-y_hat[:,1])
t2 = np.var(y_hat[:,0]-y_hat[:,2])
t3 = np.var(y_hat[:,0]-y_hat[:,3])
t4 = np.var(y_hat[:,1]-y_hat[:,2])
t5 = np.var(y_hat[:,1]-y_hat[:,3])
t6 = np.var(y_hat[:,2]-y_hat[:,3])
tovar = (t1 + t2 + t3 + t4 + t5 + t6) / 6



