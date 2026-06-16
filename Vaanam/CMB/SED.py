import numpy as np
from scipy import interpolate
from .constants import c, h, k, Tcmb

class SED:
    def __init__(self, function = None, nu = None, B = None):
        
        self.function = function
        self.nu = nu
        self.B  = B

        if (nu is not None) & (B is not None):
            self.function = interpolate.PchipInterpolator(nu, B, extrapolate = False)


    def eval(self, nu):
        return self.function(nu)
    
    def __mul__(self, other):
        
        New = self.__class__(**{k:v for k, v in vars(self).items() if not callable(v)})

        if isinstance(other, SED):
            New.eval = lambda nu : self.eval(nu) * other.eval(nu)
        else:
            New.eval = lambda nu : self.eval(nu) * other
        
        return New
    
    def __div__(self, other):

        New = self.__class__(**{k:v for k, v in vars(self).items() if not callable(v)})
        
        if isinstance(other, SED):
            New.eval = lambda nu : self.eval(nu) / other.eval(nu)
        else:
            New.eval = lambda nu : self.eval(nu) / other
        
        return New
    
    __rmul__ = __mul__
    __rdiv__ = __truediv__ = __rtruediv__ = __div__

    def __sub__(self, other):

        New = self.__class__(**{k:v for k, v in vars(self).items() if not callable(v)})
        
        if isinstance(other, SED):
            New.eval = lambda nu : self.eval(nu) - other.eval(nu)
        else:
            New.eval = lambda nu : self.eval(nu) - other
        
        return New
    

class Uniform(SED):
    def eval(self, nu): return np.ones_like(nu)

    
class BlackBody(SED):
    def __init__(self, T, **kwargs):
        self.T = T
        super().__init__(**kwargs)

    def eval(self, nu):
        term1 = 2*h*nu**3/c**2
        term2 = 1/(np.exp(h*nu/k/self.T) - 1)
        return term1 * term2

    def derivative_T(self, nu):
        term1 = 2*h**2*nu**4/c**2/k
        term2 = np.exp(h*nu/k/self.T)/(np.exp(h*nu/k/self.T) - 1)**2
        term3 = 1/self.T**2
         
        return term1 * term2 * term3


def convert_B_to_deltaT(nu): return 1/BlackBody(Tcmb).derivative_T(nu) * 1e6 #Kelvin to microkelvin.


class dBdT(BlackBody):
    def eval(self, nu): return self.derivative_T(nu)

    
class PowerLaw(SED):
    def __init__(self, alpha, **kwargs):
        self.alpha = alpha
        super().__init__(**kwargs)

    def eval(self, nu):
        return nu**self.alpha * convert_B_to_deltaT(nu)


class ModifiedBlackBody(BlackBody):
    
    def __init__(self, T, beta, **kwargs):
        self.beta = beta
        super().__init__(T, **kwargs)   

    def eval(self, nu): return nu**self.beta * super().eval(nu) * convert_B_to_deltaT(nu)
    def derivative_T(self, nu): return nu**self.beta * convert_B_to_deltaT(nu)


class tSZ(SED):

    def eval(self, nu): 
        x = h*nu/k/Tcmb
        g = x/np.tanh(x/2) - 4
        return g