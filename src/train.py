from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
def split_data(X,y):
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

    return X_train,X_test,y_train,y_test

def train_model(X_train,y_train):
    model=LinearRegression()
    model.fit(X_train,y_train)
    return model

def evaluate_model(model,X_test,y_test):
    y_pred=model.predict(X_test)
    mae=mean_absolute_error(y_test,y_pred)
    mse=mean_squared_error(y_test,y_pred)
    r2=r2_score(y_test,y_pred)
    return mae,mse,r2