from typing import Optional, List
from fastapi import FastAPI, Query, Path, Body, HTTPException, status, Depends
from pydantic import BaseModel, Field
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

origins = [
    ""
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=[""],
    allow_headers=["*"],
)

class Item(BaseModel):
    name: str
    description: Optional[str] = None
    price: float
    tax: Optional[float] = None

class User(BaseModel):
    username: str
    fullname: Optional[str] = None

@app.get("/")
def readroot():
    return {"Hello": "World"}

@app.get("/items/")
def readitem(skip: int = 0, limit: int = 10):
    return {"skip": skip, "limit": limit}

@app.get("/items/{item_id}")
def read_item_by_id(item_id: int, q: Optional[str] = None):
    return {"item_id": item_id, "q": q}



# if __name__ == "__main":
#     import uvicorn
#     uvicorn.run(app, host="127.0.0.1", port=8000)
