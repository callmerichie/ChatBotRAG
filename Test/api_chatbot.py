from typing import Optional, List
from fastapi import FastAPI, Query, Path, Body, HTTPException, status, Depends
from pydantic import BaseModel, Field
from fastapi.middleware.cors import CORSMiddleware
from query_data import query_chatbot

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


# ricevo
class Context(BaseModel):
    content: str
    sentBy: str


class ChatBotData(BaseModel):
    answerType: str
    argument: str
    context: List[Context]
    engine: str
    question: str


class Response(BaseModel):
    answer: str
    text: List[str]
    sources: List[str]


@app.post("/response",response_model=Response)
def post_response(var: ChatBotData):
    # passo la domanda dell'utente al chatbot
    promptType = var.answerType
    question = var.question
    engine = var.engine
    argument = var.argument
    context = var.context

    response = query_chatbot(promptType, question, engine, argument, context)

    print(response)

    return response

x = """
{
  "answerType": "Precisa",
  "argument": "Produzione",
  "context": [
    {
      "content": "",
      "sentBy": ""
    }
  ],
  "engine": "BAAI",
  "question": "Chi è Bruno Bozzetto?"
}
"""

# mando
# class Sources(BaseModel):
#     source: str
#     text: str
#
# class Texts(BaseModel):
#     text: str