from model.tinyllama import LocalTinyLlamaModel
from agno.agent import Agent

# Instantiate the model wrapper
model = LocalTinyLlamaModel(
    model_path="./model/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
    n_ctx=2048,
    n_threads=4,
    chat_format="llama-2",
    verbose=False
)

agent = Agent(
    name="TinyAgent",
    model=model,
    tools=[],            # Add your tool objects here later
    markdown=True,
    add_history_to_context=False
)

# Example of calling the agent
response = agent.run("What is the capital of France?")
print(response.content)
