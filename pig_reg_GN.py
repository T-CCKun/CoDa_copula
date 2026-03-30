# -*- coding: utf-8 -*-
"""
Created on Tue Oct 18 09:15:03 2022

@author: Eric LIU
"""
import time
#import pandas as pd
import numpy as np
from scipy.integrate import quad 
#from  tqdm import tqdm
np.set_printoptions(precision=4)   
def B(x1,eta,phi):
    x2=1-x1
    mu1=eta*phi
    mu2=(1-eta)*phi
    a=1/2
    b=(x2*mu1**2+x1*mu2**2)/(x1*x2)
    int3=quad(lambda s:np.exp(-a*(b/s+s))/(s**3),0,np.infty)
    int2=quad(lambda s:np.exp(-a*(b/s+s))/(s**2),0,np.infty)
    return int3[0]/int2[0] 

def pigreg_likelihood(y,x,pra):
    ga=pra[0:pra.shape[0]-1]
    phi=pra[-1]
    x1=y
    u=x
    eta=np.exp(u.dot(ga))/(1+np.exp(u.dot(ga)))
    mu1=eta*phi
    mu2=(1-eta)*phi
    x2=1-x1
    a=1/2
    b=(x2*mu1**2+x1*mu2**2)/(x1*x2)
    c=mu1*mu2/(2*np.pi)*np.power(x1*x2,-3/2)*np.exp(mu1+mu2)
    int1=quad(lambda s:np.exp(-a*(b/s+s))/(s**2),0,np.infty)
    return int1[0]*c.squeeze()

def pig_cdf(y,x,pra):
    int1=quad(lambda s: pigreg_likelihood(s,x,pra),0,y)
    return int1[0]
from pynverse import inversefunc
n=1
x1=np.ones(shape=(1,n))
x2=np.array(np.random.binomial(1,0.5,n))
x3=np.array(np.random.uniform(0,5,n))
x=np.vstack((x1,x2,x3)).T
pra=np.array([1.5,1,-0.5,0.5])
p=0.8
def pig_q(p,x,pra):
    f=(lambda y: pig_cdf(y,x,pra))
    re=inversefunc(f,y_values=p,domain=(0,1))
    while(re>=1 or re<=0):
        re=inversefunc(f,y_values=p,domain=(0,1))
    return re
    
    
 
#####derivative of pig_pdf_eta_phi######################################
def partial_pig(y,eta,phi):
    c=eta*(1-eta)*phi**2*np.exp(phi)/(2*np.pi)
    c_eta=(1-2*eta)*phi**2*np.exp(phi)/(2*np.pi)
    c_phi=c*(2+phi)/phi
    b=eta**2*phi**2/y+(1-eta)**2*phi**2/(1-y)
    int1=quad(lambda s:np.exp(-0.5*(b/s+s))/(s**3),0,np.infty)[0]
    int0=quad(lambda s:np.exp(-0.5*(b/s+s))/(s**2),0,np.infty)[0]
    int_eta=-phi**2*(eta-y)/y/(1-y)*int1
    int_phi=-phi*(eta**2/y+(1-eta)**2/(1-y))*int1
    pigpdf_eta=(y*(1-y))**(-3/2)*(int0*c_eta+c*int_eta)
    pigpdf_phi=(y*(1-y))**(-3/2)*(int0*c_phi+c*int_phi)
    return np.hstack((pigpdf_eta,pigpdf_phi))
#####derivative of pig_pdf_regression######################################
def partial_pigreg(y,x,pra):
    ga=pra[0:pra.shape[0]-1]
    phi=pra[-1]
    eta=np.exp(x.dot(ga))/(1+np.exp(x.dot(ga))).squeeze()
    f_ga=partial_pig(y,eta,phi)[0]*eta/(1+np.exp(x.dot(ga)))*x.squeeze()
    f_phi=partial_pig(y,eta,phi)[1]
    return np.hstack((f_ga,f_phi))
    
def pigreg_q(y,x,pra):####Q function#####
    ga=pra[0:pra.shape[0]-1]
    phi=pra[-1]
    eta=(np.exp(x.dot(ga))/(1+np.exp(x.dot(ga))))
    yy=y*(1-y)
    b=B(y,eta,phi)   
    return 2*np.log(phi)+phi+np.exp(x.dot(ga))-2*eta-phi**2/2*b/yy*(eta**2-2*y*eta+y)
def pigreg_q_score(y,x,pra):###based on MM Q function
    ga=pra[0:pra.shape[0]-1]
    phi=pra[-1]
    eta=(np.exp(x.dot(ga))/(1+np.exp(x.dot(ga))))
    yy=y*(1-y)
    b=B(y,eta,phi)   
    sf1=(x-2*x*eta-phi**2*b*eta*(1-eta)*(eta-y)/yy*x).squeeze()
    sf2=2/phi+1-phi*b/yy*(eta**2-2*y*eta+y)
    return np.hstack((sf1,sf2))


def sampling0_pig_reg(pra,x):
    ga=pra[0:pra.shape[0]-1]
    phi=pra[-1]
    eta=(np.exp(x.dot(ga))/(1+np.exp(x.dot(ga))))
    a=eta*phi
    b=(1-eta)*phi
    y1=np.random.wald(a,a**2,1)
    y2=np.random.wald(b,b**2,1)
    return y1/(y1+y2)


def sampling_pig_reg(pra,x,n):
    re=[]
    for i in range(n):
        x1=np.array(x[i,:]).squeeze()
        re.append(sampling0_pig_reg(pra,x1))
    return re

#######Gauss-Newtown FOR PIG REG##########################################

def Pigreg_mle_GN(y,x,pra0,e):
    n=len(y)
    Q=np.sum(np.array(list(map(lambda j:pigreg_q(y[j],x[j,:],pra0),range(n)))))
    t=1
    pra=pra0
    err=10
    j=0
    while(err>e and j<500):
        j+=1
        g=np.array(list(map(lambda j:pigreg_q_score(y[j],x[j,:],pra),range(n))))
        gradients=np.sum(g,axis=0)
        H=(g.T).dot(g)
        in_H=np.linalg.inv(H)
        pra=pra+t*in_H.dot(gradients.T)
        Q_new=np.sum(np.array(list(map(lambda j:pigreg_q(y[j],x[j,:],pra),range(n)))))
        if Q>Q_new:
            t=t*0.5
        err=np.abs(Q-Q_new)
        #print(err)
        # print(pra)
        Q=Q_new
    return pra,err,j,Q


# n=1
# np.random.seed(1)
# pra=np.array([1.5,1,-0.5,2])
# x1=np.ones(shape=(1,n))
# x2=np.array(np.random.binomial(1,0.5,n))
# x3=np.array(np.random.uniform(0,5,n))
# x=np.vstack((x1,x2,x3)).T
# sample=sampling_pig_reg(pra,x,n)
# y=np.array(sample).squeeze()
# pra0=np.array([1,1,-0.8,1])
# e=0.00001
# pra0=np.array([-0.07,-0.05,0.1,	0.05,2.3])
# pra0=np.array([-2.7969,-0.22,0.53,	0.22,2.3])
# pra0=np.array([0.0756,-0.0077,0.0561,	0.0425,2.2])
# start = time.time()
# re=Pigreg_mle_GN(y,x,pra0,e)
# end = time.time()
# end-start
# print(re)

import pandas as pd
NPK = pd.read_csv("NPK_env.csv")

y = np.array([NPK[['K_co', 'N_co', 'P_co']]]).squeeze()
# x = np.array([NPK[['X0','EVI','NDMI','GDD_lg']]]).squeeze()
from scipy.stats import beta
beta.fit(y[:,1], floc=0, fscale=1)
n = len(y)
x1=np.ones(shape=(1,n))
x=np.vstack((x1)).T

w = y[:,1]/(1-y[:,0])
beta.fit(w, floc=0, fscale=1)
w1 = np.log(y[:,1]/(1-y[:,0])/(1-y[:,1]/(1-y[:,0])))
w0 = np.log(y[:,1]/(1-y[:,1]))

beta10 = (np.linalg.inv((x.T).dot(x)).dot(x.T)).dot(w1)

pra0 = np.array([2.5, 13])

re = Pigreg_mle_GN(w,x,pra0,0.01)


int = quad(lambda s:s**(-3)*np.exp(-s),re[0][0]+re[0][1],np.infty)
int[0]*re[0][0]*re[0][1]*np.exp(re[0][0]+re[0][1])
np.exp(re[0][0])/(1+np.exp(re[0][0]))
