# -*- coding: utf-8 -*-
"""
Created on Tue Oct 25 13:51:58 2022

@author: Eric LIU
"""
import time
import pandas as pd
import numpy as np
from scipy.integrate import quad 
from scipy.special import gamma
from scipy.stats import beta
#from  tqdm import tqdm
np.set_printoptions(precision=4)  

######################one-sample likelihood#################
def betareg_likelihood(y,x,pra):
    ga=pra[0:pra.shape[0]-1]
    phi=pra[-1]
    u=x
    eta=np.exp(u.dot(ga))/(1+np.exp(u.dot(ga)))
    mu1=eta*phi
    mu2=(1-eta)*phi
    return gamma(mu1+mu2)/(gamma(mu1)*gamma(mu2))*y**(mu1-1)*(1-y)**(mu2-1)
##############cdf##############################
def beta_cdf(y,x,pra):
    int1=quad(lambda t: betareg_likelihood(t,x,pra),0,y)
    return int1[0]
from pynverse import inversefunc
# n=1
# x1=np.ones(shape=(1,n))
# x2=np.array(np.random.binomial(1,0.5,n))
# x3=np.array(np.random.uniform(0,5,n))
# x=np.vstack((x1,x2,x3)).T
# pra=np.array([1.5,1,-0.5,4])
# p=0.8
def beta_q(p,x,pra):
    # ga=pra[0:pra.shape[0]-1]
    # phi=pra[-1]
    # u=x
    # eta=np.exp(u.dot(ga))/(1+np.exp(u.dot(ga)))
    # mu1=eta*phi
    # mu2=(1-eta)*phi
    # return beta.ppf(p,mu1,mu2).squeeze()
    f=(lambda y: beta_cdf(y,x,pra))
    re=inversefunc(f,y_values=p,domain=(0,1))
    while(re>=1 or re<=0):
        re=inversefunc(f,y_values=p,domain=(0,1))
    return re
    
    
############scroe function#################################
from scipy.special import psi
def betareg_score(y,x,pra):#based one one-sample log-likelihood
    ga=pra[0:pra.shape[0]-1]
    phi=pra[-1]
    u=x
    eta=np.exp(u.dot(ga))/(1+np.exp(u.dot(ga)))
    pa_logli_eta=phi*(np.log(y/(1-y))-(psi(eta*phi)-psi(phi-phi*eta)))
    pa_eta=eta*(1-eta)
    pa_eta_beta=x
    sf1=pa_logli_eta*pa_eta*pa_eta_beta.squeeze()
    #######for phi########
    ystar=np.log(y/(1-y))
    etastar=psi(eta*phi)-psi(phi-phi*eta)
    sf2=eta*(ystar-etastar)+np.log(1-y)-psi(phi-phi*eta)+psi(phi).squeeze()
    return np.hstack((sf1,sf2))

#######Gauss-Newtown FOR BETA REG##########################################

def Betareg_mle_GN(y,x,pra0,e):
    n=len(y)
    Q=np.sum(np.array(list(map(lambda j:np.log(betareg_likelihood(y[j],x[j,:],pra0)),range(n)))))
    t=1
    pra=pra0
    err=10
    j=0
    while(err>e and j<500):
        j+=1
        g=np.array(list(map(lambda j:betareg_score(y[j],x[j,:],pra),range(n))))
        gradients=np.sum(g,axis=0)
        H=(g.T).dot(g)
        in_H=np.linalg.inv(H)
        pra=pra+t*in_H.dot(gradients.T)
        Q_new=np.sum(np.array(list(map(lambda j:np.log(betareg_likelihood(y[j],x[j,:],pra)),range(n)))))
        if Q>Q_new:
            t=t*0.5
        err=np.abs(Q-Q_new)
        #print(err)
        #print(pra)
        Q=Q_new
    return pra,err,j,Q
# e=0.00001
# data=pd.read_csv("hospital_yr1990.csv")
# #data=pd.read_csv("hospital_yr8890.csv")
# y=np.array(data['y'])
# x=(np.array(data.loc[:,['c','gender','age','day'] ])).astype(float)
# x[:,2:4]=np.log(x[:,2:4])
# #xx=np.log(x/(1-x))
# #ga0=(np.linalg.inv(u.T*u)*u.T*x).T
# #ga0=(np.linalg.inv(u.T*u)*u.T*xx).T
# #pra0=np.array([-0.07,-0.05,0.1,	0.05,2.3])
# pra0=np.array([-2.7969,-0.22,0.53,	0.22,2.3])
# #1990#
# #pra0=np.array([0.0756,-0.0077,0.0561,	0.0425,2.2])
#####################sampling################################
def sampling0_beta_reg(pra,x):
    ga=pra[0:pra.shape[0]-1]
    phi=pra[-1]
    eta=(np.exp(x.dot(ga))/(1+np.exp(x.dot(ga))))
    a=eta*phi
    b=(1-eta)*phi
    return np.random.beta(a,b,1)

def sampling_beta_reg(pra,x,n):
    re=[]
    for i in range(n):
        x1=np.array(x[i,:]).squeeze()
        re.append(sampling0_beta_reg(pra,x1))
    return re
# n=1
# #np.random.seed(1)
# x1=np.ones(shape=(1,n))
# x2=np.array(np.random.binomial(1,0.5,n))
# x3=np.array(np.random.uniform(0,5,n))
# x=np.vstack((x1,x2,x3)).T
# pra=np.array([1.5,1,-0.5,2])
# sample=sampling_beta_reg(pra,x,n)
# y=np.array(sample).squeeze()
# pra0=np.array([1,1,-0.8,1])
#
# Betareg_mle_GN(y,x,pra0,e)


import pandas as pd
NPK = pd.read_csv("NPK_env.csv")

y = np.array([NPK[['K_co', 'N_co', 'P_co']]]).squeeze()

from scipy.stats import beta
beta.fit(y[:,0], floc=0, fscale=1)
n = len(y)
x1=np.ones(shape=(1,n))
x=np.vstack((x1)).T
w0 = np.log(y[:,0]/(1-y[:,0]))
beta10 = (np.linalg.inv((x.T).dot(x)).dot(x.T)).dot(w0)

pra0 = np.array([-0.8, 33])

re = Betareg_mle_GN(y[:,0],x,pra0,0.01)

eta = np.exp(re[0][0])/(1+np.exp(re[0][0]))

eta*(1-eta)/(1+(1-eta)*re[0][1])