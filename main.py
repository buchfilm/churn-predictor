from fastapi import FastAPI
from sklearn.linear_model import LogisticRegression

X = [[1, 5], [2, 4], [3, 4], [12, 1], [24, 0], [36, 1]]
y = [1, 1, 1, 0, 0, 0]

model = LogisticRegression()
model.fit(X, y)

app = FastAPI()

@app.get("/churn")
def churn(months: int, complaints: int):
    result = model.predict([[months, complaints]])[0]
    return {"will_leave": bool(result)}
