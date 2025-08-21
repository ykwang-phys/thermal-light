import math
import numpy as np
import matplotlib.pyplot as plt
import scipy.linalg as linalg
from random import random
import scipy.optimize as opt
from scipy.integrate import quad
from scipy import integrate
from scipy.special import comb, perm,gamma, factorial
from scipy.linalg import expm, sinm, cosm, fractional_matrix_power
from scipy.stats import norm
from matplotlib.ticker import MultipleLocator, FormatStrFormatter

def gaussian(x,mu,sigma):
    result=np.exp(-(x-mu)**2/sigma**2)/np.sqrt(np.pi)/sigma
    return result

def gaussian_vec(N):
    sigma=1
    x=np.linspace(-4*sigma,4*sigma,N)
    #print (x)
    vec=np.zeros(N)
    for i in range(N):
        vec[i]=gaussian(x[i],0,sigma)
    return vec
    
def C(s,m,N):
    
    return np.exp(1j*2*np.pi*s*m/N)/np.sqrt(N)

def Lambda(s1,s2,n_vec):
    (N,)=np.shape(n_vec)
    n=int((N-1)/2)
    temp=1
    for m in range(N):
        temp=temp*n_vec[m]
    temp=temp**(1.0/N)
    result=0
    for m in range(N):
        result=result+np.conjugate(C(s1,m-n,N))*C(s2,m-n,N)/n_vec[m]
        
    result=result*temp

    return result

def Lambda_mat(n_vec):
    (N,)=np.shape(n_vec)
    mat=np.zeros([N,N],dtype='complex64')
    for i in range(N):
        for j in range(N):
            mat[i,j]=Lambda(i,j,n_vec)
            
    return mat

def V(n_vec):
    (N,)=np.shape(n_vec)
    temp=1
    for m in range(N):
        temp=temp*n_vec[m]
    temp=temp**(1.0/N)
    lambda_mat=Lambda_mat(n_vec)
    inv_lambda_mat=np.linalg.inv(lambda_mat)
    lambda_det=np.linalg.det(lambda_mat)
    
    mat1=np.identity(N,dtype='complex64')/2.0
    mat1=mat1+0.5*temp/lambda_det*(inv_lambda_mat+np.transpose(inv_lambda_mat))
    #print ('here')   
    mat2=0.5/1j*temp/lambda_det*(-inv_lambda_mat+np.transpose(inv_lambda_mat))
    
    result1=np.append(mat1,mat2,axis=1)
    result2=np.append(np.transpose(mat2),mat1,axis=1)
    
    result=np.append(result1,result2,axis=0)
    
    return result

def Omega(N):
    I=np.identity(N,dtype='complex64')
    zero=np.zeros([N,N],dtype='complex64')
    temp1=np.append(zero,I,axis=1)
    temp2=np.append(-I,zero,axis=1)
    result=np.append(temp1,temp2,axis=0)
    return result

def Vaux(V1,V2,N):
    omega=Omega(N)
    temp=np.dot(np.transpose(omega),np.linalg.inv(V1+V2))
    temp2=omega/4.0+np.dot(V2,np.dot(omega,V1))
    Vaux=np.dot(temp,temp2)
    return Vaux

def Ftot4(V1,V2,N):
    vaux=Vaux(V1,V2,N)
    omega=Omega(N)
    I=np.identity(2*N)
    temp1=I+fractional_matrix_power(np.dot(vaux,omega),-2)/4.0
    temp2=fractional_matrix_power(temp1,0.5)+I
    temp3=2*np.dot(temp2,vaux)
    result=np.linalg.det(temp3)
    return result

def F(V1,V2,N):
    temp=np.linalg.det(V1+V2)
    ftot4=Ftot4(V1,V2,N)
    #print (temp,ftot4)
    result=(ftot4/temp)**0.25
    return result

    



#Fig 1
N=21
M=15
delta_n=np.linspace(0,10,M)
n_min=1
ratio1=0.5
f_1=np.zeros(M,dtype='complex64')
ratio2=0.1
f_2=np.zeros(M,dtype='complex64')
ratio3=0.01
f_3=np.zeros(M,dtype='complex64')
for i in range(M):
    print (i)
    n_max=n_min+delta_n[i]
    n_mean=(n_min+n_max)*0.5
    
    n_vec1=np.linspace(n_min*ratio1,n_max*ratio1,N)
    n_vec2=np.linspace(n_mean*ratio1,n_mean*ratio1,N)
    V1=V(n_vec1)
    V2=V(n_vec2)
    f_1[i]=F(V1,V2,N)
    
    n_vec1=np.linspace(n_min*ratio2,n_max*ratio2,N)
    n_vec2=np.linspace(n_mean*ratio2,n_mean*ratio2,N)
    V1=V(n_vec1)
    V2=V(n_vec2)
    f_2[i]=F(V1,V2,N)

    n_vec1=np.linspace(n_min*ratio3,n_max*ratio3,N)
    n_vec2=np.linspace(n_mean*ratio3,n_mean*ratio3,N)
    V1=V(n_vec1)
    V2=V(n_vec2)
    f_3[i]=F(V1,V2,N)
    

ax=plt.subplot(1,1,1)



ax.spines['bottom'].set_linewidth(2)
ax.spines['left'].set_linewidth(2)
ax.spines['top'].set_linewidth(2)
ax.spines['right'].set_linewidth(2)
plt.xticks(fontsize=25)
plt.yticks(fontsize=25)

plt.plot(delta_n,np.real(f_1),linewidth=3,linestyle='-')
plt.plot(delta_n,np.real(f_2),linewidth=3,linestyle='--')
plt.plot(delta_n,np.real(f_3),linewidth=3,linestyle='-.')

plt.show()
foo_fig = plt.gcf() # 'get current figure'
#foo_fig.savefig('ratio'+'.jpg', format='jpg', dpi=1000,bbox_inches = 'tight')






#Fig 2

N=21  #N must be 2n+1


M=45
ratio_=np.logspace(-3,0,M)
f_=np.zeros(M,dtype='complex64')
n_center=0.065
for i in range(M):
    print (i)
    ratio=ratio_[i]
    n_vec1=gaussian_vec(N)
    V1=V(n_vec1*ratio)
    n_vec2=np.linspace(n_center,n_center,N)
    V2=V(n_vec2*ratio)
    f_[i]=F(V1,V2,N)
    

ax=plt.subplot(1,1,1)


ymajorLocator   = MultipleLocator(0.2) 
ax.yaxis.set_major_locator(ymajorLocator)
ax.spines['bottom'].set_linewidth(2)
ax.spines['left'].set_linewidth(2)
ax.spines['top'].set_linewidth(2)
ax.spines['right'].set_linewidth(2)
plt.xticks(fontsize=25)
plt.yticks(fontsize=25)

plt.semilogx(ratio_,f_,linewidth=3)

plt.show()
foo_fig = plt.gcf() # 'get current figure'
#foo_fig.savefig('ncenter'+str(n_center)+'gaussian.jpg', format='jpg', dpi=1000,bbox_inches = 'tight')
