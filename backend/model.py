from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import GradientBoostingRegressor

def get_models():
    return {
        "Linear Regression": LinearRegression(),
        "SVM": SVR(),
        "KNN": KNeighborsRegressor(),
        "Decision Tree": DecisionTreeRegressor(),
        "Neural Network": MLPRegressor(max_iter=300),
        "EDTC (Boosted Tree)": GradientBoostingRegressor()
    }