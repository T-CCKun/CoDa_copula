# -*- coding: utf-8 -*-
"""
Created on Tue Nov 15 20:19:19 2022

@author: Eric LIU
"""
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

def gaussiancop_pdf(cdf,Om):
    d=len(cdf)
    q=norm.ppf(cdf)
    Om1=np.linalg.det(Om)**-0.5
    invOm=np.linalg.inv(Om)
    return Om1*np.exp(-0.5*q.dot(invOm-np.eye(d)).dot(q))
##############需要定义每个维度的边际##################
def joint_density(y,x,prab,prap,pras,Om):#(eq:2.3)
    #################
    cdf=np.array([bg.beta_cdf(y[0], x, prab),pg.pig_cdf(y[1], x, prap),sg.simplex_cdf(y[2], x, pras)])
    #####################
    c=gaussiancop_pdf(cdf,Om)
    ##################################
    pdf1=bg.betareg_likelihood(y[0],x,prab)
    pdf2=pg.pigreg_likelihood(y[1],x,prap)
    pdf3=sg.simplexreg_likelihood(y[2],x,pras)
   ################################### 
    return c*pdf1*pdf2*pdf3

##############score funciton################################

##############score of l_c##########################
#cdf=np.array([0.2,0.1,0.8])
####one sample,derivative log gaussian copula of theta#########计算最慢######
##############需要定义每个维度的边际##################
def copula_reg_scor_theta(y,x,prab,prap,pras,Om):#(eqn:3.5)
    cdf=np.array([bg.beta_cdf(y[0], x, prab),pg.pig_cdf(y[1], x, prap),sg.simplex_cdf(y[2], x, pras)])
    d=len(cdf)
    ######score for l_c_theta######################
    q=norm.ppf(cdf)
    invOm=np.linalg.inv(Om)
    a=np.eye(d)-invOm
    q_theta0=norm.pdf(q)
    #####find partial_q_theta####
    p1=quad_vec(lambda t: bg.betareg_likelihood(t,x,prab)*bg.betareg_score(t,x,prab),0,y[0])[0]
    #p1=np.array(list(map(lambda k:quad(lambda t: bg.betareg_likelihood(t,x,prab)*bg.betareg_score(t,x,prab)[k],0,y[0])[0],range(len(prab)))))
    #p2=np.array(list(map(lambda k:quad(lambda t: pg.partial_pigreg(t,x,prap)[k],0,y[1])[0],range(len(prap)))))
    p2=quad_vec(lambda t: pg.partial_pigreg(t,x,prap),0,y[1])[0]
    p3=quad_vec(lambda t: sg.simplexreg_likelihood(t,x,pras)*sg.simplexreg_score(t,x,pras),0,y[2])[0]
    #p3=np.array(list(map(lambda k:quad(lambda t: sg.simplexreg_likelihood(t,x,pras)*sg.simplexreg_score(t,x,pras)[k],0,y[2])[0],range(len(pras)))))
    intp=np.array([p1,p2,p3]).T
    q_theta=intp/q_theta0###每一列对应每个边际的协变量
    Omq=a.dot(q)
    l_c_theta=(q_theta*Omq).flatten('F')
    return l_c_theta

####one sample,derivative log gaussian copula of Omiga###############

def copula_reg_scor_Omiga(y,x,q,Om): 
    invOm=np.linalg.inv(Om)
    q=np.mat(q).T
    re=-0.5*invOm+0.5*invOm.dot(q).dot(q.T).dot(invOm)
    return re
  ##############需要定义每个维度的边际##################
def MLE_Om0(y,x,prab,prap,pras):#####for one sample
    cdf=np.array([bg.beta_cdf(y[0], x, prab),pg.pig_cdf(y[1], x, prap),sg.simplex_cdf(y[2], x, pras)])
    q=norm.ppf(cdf)
    q=np.mat(q).T
    return q.dot(q.T)

def MLE_Om(y,x,prab,prap,pras):
    n=len(y[:,0])
    o=np.array(list(map(lambda j:MLE_Om0(y[j,:],x[j,:],prab,prap,pras),range(n))))###算的慢
    sumo=np.sum(o,axis=0)
    return sumo/n
 ####one sample,total score function of theta###############
##############需要定义每个维度的边际##################   
def l_score_reg_theta(y,x,prab,prap,pras,Om):#(eqn:3.4)
    c=copula_reg_scor_theta(y,x,prab,prap,pras,Om)
    b=bg.betareg_score(y[0],x,prab)
    p=pg.pigreg_q_score(y[1],x,prap)
    s=sg.simplexreg_score(y[2],x,pras)
    return c+np.hstack((b,p,s))




def PGC_reg_mle_GN(y,x,prab0,prap0,pras0,Om0,e):
    n=len(y[:,0])
    d=x.shape[1]+1
    Q=np.sum(np.array(list(map(lambda j:np.log(joint_density(y[j,:],x[j,:],prab0,prap0,pras0,Om0)),range(n)))))
    t=1
    prab=prab0
    pras=pras0
    prap=prap0
    pra=np.hstack((prab,prap,pras))
    Om=Om0
    err=10
    j=0
    while(err>e and j<50):
        j+=1
        g=np.array(list(map(lambda j:l_score_reg_theta(y[j,:],x[j,:],prab,prap,pras,Om),range(n))))
        gradients=np.sum(g,axis=0)
        H=(g.T).dot(g)
        in_H=np.linalg.inv(H)
        pra=pra+t*in_H.dot(gradients.T)
        prab=pra[:d]
        prap=pra[d:2*d]
        pras=pra[2*d:3*d]
        Om=MLE_Om(y,x,prab,prap,pras)
        Q_new=np.sum(np.array(list(map(lambda j:np.log(joint_density(y[j,:],x[j,:],prab,prap,pras,Om)),range(n)))))
        if Q>Q_new:
            t=t*0.5
        if np.abs(Q_new)>=e:
            err=np.abs(Q-Q_new)/np.abs(Q)
        else:
            err=np.abs(Q-Q_new)
        Q=Q_new
        #print(Q,err,j)
    return pra,Om,err,j
   
#############sampling#################################
######################################################  
####generate u from Gaussian coupla#########################

def sample_u(Om):####sample size=1
    d=len(Om)
    A=np.linalg.cholesky(Om)
    z=np.random.multivariate_normal(mean=np.zeros(d), cov=np.eye(d), size=1).T
    x=A.T.dot(z)
    return norm.cdf(x).squeeze()

##############需要定义每个维度的边际##################
def sample_Gau_cop0(x,pra,Om):#sample size=1
    d=len(x)+1
    prab=pra[:d]
    prap=pra[d:2*d]
    pras=pra[2*d:3*d]
    u=sample_u(Om)
    y1=bg.beta_q(u[0],x,prab)
    y2=pg.pig_q(u[1],x,prap)
    y3=sg.simplex_q(u[2],x,pras)
    return np.hstack((y1,y2,y3))

def sample_Gau_cop(x,pra,Om,n):
    re=[]
    for i in range(n):
        x0=np.array(x[i,:])
        re.append(sample_Gau_cop0(x0,pra,Om))
    return np.array(re)

pra=np.array([-0.5,0.5,1,1,-0.5,0.5,1,1,-0.5,0.5,1,1])
n=1
np.random.seed(1)
x1=np.ones(shape=(1,n))
x2=np.array(np.random.binomial(1,0.5,n))
x3=np.array(np.random.uniform(0,5,n))
x=np.vstack((x1,x2,x3)).T
Om=np.array([[1,  -0.5,  0.3],
                 [-0.5,  1, -0.5],
                 [0.3,-0.5, 1]])
np.linalg.eigvals(Om)
#############################
np.random.seed(1)
y=sample_Gau_cop(x,pra,Om,n)
# e=0.01
# pra0=np.array([1.4,0.8,-0.4,1.5])
# prab0=bg.Betareg_mle_GN(y[:,0],x,pra0,e)[0]
# prap0=pg.Pigreg_mle_GN(y[:,1],x,pra0,e)[0]
# pras0=sg.Simplexreg_mle_GN(y[:,2],x,pra0,e)[0]
# Om0=MLE_Om(y,x,prab0,prap0,pras0)
# start = time.time()
# re=PGC_reg_mle_GN(y,x,prab0,prap0,pras0,Om0,e)
# end = time.time()
# (end-start)/60
# print(re)

re_nan=np.array([[np.nan,5,3],[np.inf,2,1]])
np.isnan(re_nan).any()
while(np.isnan(re_nan[0]).any()==True or np.isnan(re_nan[1]).any()==True):
    print(0)
    
while(np.isnan(re_nan).any()==True or np.isinf(re_nan).any()==True):
    print(0)
    
# data=pd.read_csv("arctic lake.csv")
# y=np.array(data.loc[:,['sand','silt','clay'] ]).astype(float)
# x=np.array(data.loc[:,['c','logdep']])
# pra=np.array([1.5,1,-0.5,2])
# prab0=pra
# pras0=pra
# prap0=pra
# Om0=np.array([ [1,  0.8,  0.2],
#                 [0.8,  1, -0.6],
#                 [0.2,-0.6, 1]])


################simulation for COPULA model###########################
#####################################################################
########################################################################
from  tqdm import tqdm
pra=np.array([2,0.5,-1,3,2,0.5,-1,3,2,0.5,-1,3])
Om=np.array([[1,  -0.5,  0.3],
                 [-0.5,  1, -0.5],
                 [0.3,-0.5, 1]])####given the true value
n=20########sample size
G=5
e=0.01###估计精度
dim=len(Om)
np.random.seed(6)
x1=np.ones(shape=(1,n))
x2=np.array(np.random.binomial(1,0.5,n))
x3=np.array(np.random.uniform(0,5,n))
x=np.vstack((x1,x2,x3)).T###########given and fixed the covariate variable
pra0=np.array([1.8,0.4,-0.8,2.5])####starting value
#np.linalg.eigvals(Om)
##############################
######存储计算结果#####################
th_hat=np.zeros(shape=(G,len(pra)))################回归系数
Om_hat=np.zeros(shape=(G,len(Om),len(Om)))#############协方差矩阵
it=np.zeros(shape=(G,1))##############迭代次数
err=np.zeros(shape=(G,1))##################误差
for i in tqdm(range(0,G)):
    y=sample_Gau_cop(x,pra,Om,n)
    prab0=bg.Betareg_mle_GN(y[:,0],x,pra0,e)[0]
    prap0=pg.Pigreg_mle_GN(y[:,1],x,pra0,e)[0]
    pras0=sg.Simplexreg_mle_GN(y[:,2],x,pra0,e)[0]
    Om0=MLE_Om(y,x,prab0,prap0,pras0)
    re=PGC_reg_mle_GN(y,x,prab0,prap0,pras0,Om0,e)
    while(np.isnan(re[0]).any()==True or np.isnan(re[1]).any()==True):
        y=sample_Gau_cop(x,pra,Om,n)
        prab0=bg.Betareg_mle_GN(y[:,0],x,pra0,e)[0]
        prap0=pg.Pigreg_mle_GN(y[:,1],x,pra0,e)[0]
        pras0=sg.Simplexreg_mle_GN(y[:,2],x,pra0,e)[0]
        Om0=MLE_Om(y,x,prab0,prap0,pras0)
        re=PGC_reg_mle_GN(y,x,prab0,prap0,pras0,Om0,e)
    th_hat[i,:]=re[0]
    Om_hat[i,:,:]=re[1]
    err[i]=re[2]
    it[i]=re[3]


A_MLE_th_hat=np.mean(th_hat,axis=0)
A_MLE_Om_hat=np.mean(Om_hat,axis=0)
th_std=np.std(th_hat,ddof=1,axis=0)
th_MSE=th_std**2+(A_MLE_th_hat-pra)**2
Om_std=np.std(Om_hat,ddof=1,axis=0)
Om_MSE=Om_std**2+(A_MLE_Om_hat-Om)**2


A_MLE_th_hat
A_MLE_Om_hat
th_std
th_MSE
Om_std
Om_MSE


##########################积分计算测试#############
################################################
##TypeError: cannot determine truth value of Relational

#########################################


from sympy import symbols, integrate, cos, sin

# 定义符号变量
y1, y2, y3 = symbols('y1 y2 y3')

def int_joint_density(y1,y2,y3,*args):#(eq:2.3)
    x, prab, prap, pras, Om = args
    #################
    cdf=np.array([bg.beta_cdf(y1, x, prab),pg.pig_cdf(y2, x, prap),sg.simplex_cdf(y3, x, pras)])
    #####################
    c=gaussiancop_pdf(cdf,Om)
    ##################################
    pdf1=bg.betareg_likelihood(y1,x,prab)
    pdf2=pg.pigreg_likelihood(y2,x,prap)
    pdf3=sg.simplexreg_likelihood(y3,x,pras)
   ###################################
    return c*pdf1*pdf2*pdf3

prab = np.array([-0.5,0.5,1,1])
prap = np.array([-0.5,0.5,1,1])
pras = np.array([-0.5,0.5,1,1])
# 定义内层积分的上下限，假设上下限是变量
x_lower = 0
x_upper = 1 - (y1+y2)
# 定义外层积分的上下限
y_lower = 0
y_upper = 1 - y1
# 定义最外层积分的上下限
z_lower = 0
z_upper = 1
# 进行内层积分
inner_integral = integrate(int_joint_density(y1,y2,y3,x, prab, prap, pras, Om), (y3, x_lower, x_upper))  # 传入额外参数a=2, b=3, c=4
outer_integral = integrate(inner_integral, (y2, y_lower, y_upper))
result = integrate(outer_integral, (y1, 0, 1))


####################以下例子运行无误#############
##############################################
from sympy import symbols, integrate, cos, sin

# 定义符号变量
x, y, z = symbols('x y z')

# 定义内层积分的上下限，假设上下限是变量
a = x**2
b = 2*x
# 定义外层积分的上下限
c = x
d = 2*x
# 定义最外层积分的上下限
e = 1
g = 2

# 定义被积函数，包含多个额外参数args
def f(x, y, z, *args):
    pp,qq = args  # 获取额外参数a, b, c
    return sin(x)*cos(y)*z*pp*qq

# 进行内层积分
inner_integral = integrate(f(x, y, z, 2, 3), (z, a, b))



# 进行外层积分
outer_integral = integrate(inner_integral, (y, c, d))


# 进行最外层积分
result = integrate(outer_integral, (x, e, g))


from sympy.abc import a, x, y
integrate(x*y, x)



