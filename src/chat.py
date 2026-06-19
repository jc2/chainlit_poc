import os
from typing import Optional, Any
import chainlit as cl
from chainlit.user import User
from chainlit.data.sql_alchemy import SQLAlchemyDataLayer

from src.database import init_db, DATABASE_URL
from src.agent import agent

# [Chainlit Concept: Data Layer]
# The data layer is responsible for persisting chat sessions, messages, and user data.
@cl.data_layer
def get_data_layer() -> Any:
    return SQLAlchemyDataLayer(conninfo=DATABASE_URL)

# [Chainlit Concept: Authentication]
# This callback triggers when a user submits the login form.
@cl.password_auth_callback
async def auth_callback(username: str, password: str) -> Optional[User]:
    # Accept any username and password for demo purposes.
    return cl.User(identifier=username)

@cl.on_chat_start
async def on_chat_start() -> None:
    # Initialize the database
    await init_db()
    
    msg = cl.Message(
        content="Hello! I am your AI assistant. How can I help you today?"
    )
    await msg.send()

@cl.on_message
async def on_message(message: cl.Message) -> None:
    try:
        # Run the agent from app.py
        result = await agent.run(message.content)
        await cl.Message(content=result.output).send()
    except Exception as e:
        await cl.Message(content=f"An error occurred: {str(e)}").send()
