import os
from typing import List, Optional, Any, Dict
from llama_cpp import Llama
from dataclasses import dataclass
from contextlib import contextmanager

@dataclass
class LocalModelResponse:
    content: str
    reasoning_content: Optional[str] = None
    redacted_reasoning_content: Optional[str] = None
    citations: Optional[str] = None
    provider_data: Optional[str] = None
    tool_executions: Optional[str] = None
    audio: Optional[str] = None
    created_at: Optional[str] = None
    images: Optional[str] = None
    videos: Optional[str] = None
    audios: Optional[str] = None
    files: Optional[str] = None
    # You can add other fields if required, e.g.:
    # messages: Optional[List[Dict[str, Any]]] = None
    # tool_calls: Optional[List[Any]] = None


class LocalTinyLlamaModel:
    def __init__(
        self,
        model_path: str,
        provider: str = "LocalTinyLlama",
        name: str = None,
        n_ctx: int = 2048,
        n_threads: int = 4,
        chat_format: Optional[str] = "llama-2",
        verbose: bool = False,
        assistant_message_role: str = "assistant",
        **llm_kwargs: Any
    ):

        self.id = f"local-tinyllama-{model_path}"
        self.provider = provider
        self.name = name or "TinyLlama-1.1B-Chat-v1.0"
        self.model_path = model_path
        self.n_ctx = n_ctx
        self.n_threads = n_threads
        self.chat_format = chat_format
        self.verbose = verbose
        self.llm_kwargs = llm_kwargs

        # Silence ggml log messages
        with self.silence_native_stdio():
            self.llm = Llama(
                model_path=model_path,
                n_ctx=n_ctx,
                n_threads=n_threads,
                chat_format=chat_format,
                verbose=verbose,
                **llm_kwargs
            )

        self.assistant_message_role = assistant_message_role

    @staticmethod
    @contextmanager
    def silence_native_stdio():
        devnull = os.open(os.devnull, os.O_WRONLY)
        saved_out, saved_err = os.dup(1), os.dup(2)
        try:
            os.dup2(devnull, 1)  # stdout
            os.dup2(devnull, 2)  # stderr
            yield
        finally:
            os.dup2(saved_out, 1)
            os.dup2(saved_err, 2)
            os.close(saved_out); os.close(saved_err); os.close(devnull)

    def generate(
        self,
        prompt: str,
        max_tokens: int = 256,
        stop: Optional[list] = None,
        temperature: Optional[float] = 0.8,
        top_p: Optional[float] = 0.95,
        **kwargs
    ) -> str:
        # filter out keys not supported by llama_cpp
        allowed = {"prompt", "max_tokens", "stop", "temperature", "top_p", "top_k", "top_p", "echo"}
        llm_kwargs = {k: v for k, v in kwargs.items() if k in allowed}
        # call the Llama model
        output = self.llm(
            prompt,
            max_tokens=max_tokens,
            stop=stop or [],
            temperature=temperature,
            top_p=top_p,
            **llm_kwargs
        )
        return output["choices"][0]["text"].strip()

    def response(
        self,
        *,
        messages: list,
        response_format=None,
        tools: list = None,
        tool_choice=None,
        tool_call_limit=None,
        **kwargs
    ) -> str:
        prompt_parts = []
        for msg in messages:
            # The Message class likely has attributes .role and .content
            role = getattr(msg, "role", None)
            content = getattr(msg, "content", "")
            if role == "system":
                prompt_parts.append(f"<|system|>\n{content}\n</s>\n")
            elif role == "user":
                prompt_parts.append(f"<|user|>\n{content}\n</s>\n")
            elif role == "assistant":
                prompt_parts.append(f"<|assistant|>\n{content}\n</s>\n")
            else:
                # fallback if unknown role
                prompt_parts.append(f"<|user|>\n{content}\n</s>\n")

        prompt_parts.append("<|assistant|>")
        prompt = "".join(prompt_parts)

        max_tokens = kwargs.get("max_tokens", 256)
        stop = kwargs.get("stop", None)

        generated = self.generate(prompt=prompt, max_tokens=kwargs.get("max_tokens", 256), stop=kwargs.get("stop", None))
        return LocalModelResponse(
            content=generated,
            reasoning_content=None,
            redacted_reasoning_content=None,
            citations=None,
            provider_data=None,
            tool_executions=None,
            audio=None,
            created_at=None,
            images=None,
            videos=None,
            audios=None,
            files=None,
        )


    def chat(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int = 256,
        stop: Optional[List[str]] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        **kwargs: Any
    ) -> str:
        resp: Dict[str, Any] = self.llm.create_chat_completion(
            messages=messages,
            max_tokens=max_tokens,
            stop=stop,
            temperature=temperature,
            top_p=top_p,
            **kwargs
        )
        return resp["choices"][0]["message"]["content"].strip()

    def to_dict(self) -> Dict[str, Any]:
        """
        Return a dict representation of this model configuration for
        serialization by Agno.
        """
        return {
            "type": "LocalTinyLlamaModel",
            "id": self.id,
            "provider": self.provider,
            "name": self.name,
            "model_path": self.model_path,
            "n_ctx": self.n_ctx,
            "n_threads": self.n_threads,
            "chat_format": self.chat_format,
            "verbose": self.verbose,
            "llm_kwargs": self.llm_kwargs,
        }


    def get_instructions_for_model(self, tools):
        """
        Return a list of system-instruction strings based on available tools.
        :param tools: list of tools attached to the agent
        :return: list of instruction strings
        """
        instructions = [
            f"You are a helpful assistant using TinyLlama model at {self.model_path}.",
            "Answer the user’s questions clearly and concisely."
        ]
        if tools:
            instructions.append(
                f"You have access to the following tools: {', '.join(tool.name for tool in tools)}. "
                "Use them when appropriate."
            )
        return instructions

    def get_system_message_for_model(self, tools: list):
        """
        Return the system message string based on your model and the tools available.
        :param tools: List of tool objects attached to the agent.
        :return: A single system message string.
        """
        base_msg = f"You are an assistant powered by TinyLlama at {self.model_path}."
        if tools:
            tool_names = ", ".join(tool.name for tool in tools)
            return f"{base_msg} You have access to the following tools: {tool_names}. Use them wisely."
        return base_msg
