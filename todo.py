"""
A mini to-do-list that will contain all my list and also store what task i have to do
"""
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Literal, Annotated
import operator
from langchain_core.messages import ToolMessage
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt, Command
from langchain.tools import tool, ToolRuntime
from langgraph.prebuilt import ToolNode
from langgraph.graph.message import add_messages
from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.prebuilt import ToolNode, tools_condition

class Task(TypedDict):
    id:int
    title:str
    completed:bool

class TaskState(TypedDict):
    user_input:str
    action:str
    task_id: int
    tasks: list[Task]
    response:str
    history: Annotated[list[str], operator.add]
    completed_count: int
    pending_count: int
    total_count: int
    messages: Annotated[list[AnyMessage], add_messages]

def add_task(state:TaskState) -> dict:
    current_task = state.get("tasks",[])
    new_task ={
        "id": len(current_task) +1,
        "title": state['user_input'],
        "completed":False
    }
    add_new_task = current_task + [new_task] 
    history = f"Added task{len(add_new_task)}"
    return {"tasks": add_new_task,
            "history": [history]
            }

def list_task(state: TaskState) -> dict:
    current_tasks = state.get("tasks")
    if not current_tasks:
        return {"response": "No task found"}

    lines = []
    for task in current_tasks:
        status = "Completed " if task['completed'] else "Pending"
        lines.append(f"{task['id']}, {task['title']}, - {status}")

    history = "Listed Tasks"

    return {"response": "\n".join(lines), 
            "history": [history]}

def complete_task(state:TaskState) -> dict:

    tasks = state.get('tasks')
    lines = []
    for task in tasks:
        if task['completed'] == True:
            lines.append(f"{task['id']}, {task['title']}")
        else: {}
    return {"response": "\n".join(lines)}

def update_task(state:TaskState) -> dict:
    task_id = state["task_id"]
    tasks = state.get('tasks')
    for task in tasks:
        if task["id"] == task_id and task["completed"] != True:
                task["completed"] = True
        history = [f"Completed task {task_id}"]
        return {"tasks": tasks,
                "response": "Updated the task status",
                "history": history}

def route_action(state:TaskState) -> str:
    if state['action'] == 'add':
        return "add_task_action"
    elif state['action'] == 'list':
        return 'list_task_action'
    elif state['action'] == 'complete':
        return 'complete_task_action'
    elif state['action'] == 'summary':
        return 'generate_summary' 
    elif state['action'] == 'chat':
        return "go_to_assistant"
    else:
        return END

def approval_node(state:TaskState) -> Command[Literal["complete", "__end__"]]:
    approve = interrupt("Do you approve to complete?\nType (y/n): ")
    if approve:
        return Command(goto="complete")
    return Command(
        update={"response": "Task Pending"},
     
       goto=END
    )

def count_completed(state:TaskState) -> dict:
    tasks = state['tasks']
    count = 0
    for task in tasks:
        if task['completed'] == True:
            count += 1
    return {
        "completed_count": count
    }

def pending_count(state: TaskState) -> dict:
    tasks = state['tasks']
    pending_count = 0
    for task in tasks:
        if task['completed'] != True:
            pending_count += 1
    return {
        "pending_count": pending_count
    }

def total_count(state:TaskState)-> dict:
    tasks = state['tasks']
    total_count = 0
    for task in tasks:
        total_count += 1
    return {
        "total_count": total_count
    }

def generate_report(state:TaskState) ->dict:
    report = f"Task Completed: {state['completed_count']}\nTask Pending: {state['pending_count']}\nTotal Task: {state['total_count']}"
    return{
        "response": report
    }

@tool 
def get_all_tasks(runtime:ToolRuntime)->list:
    """Extract all the tasks"""
    tasks = runtime.state.get("tasks", [])
    return tasks

@tool
def get_pending_task(runtime:ToolRuntime)->list:
    """Extract all the pending tasks"""
    tasks = runtime.state.get("tasks", [])
    pending = []
    for task in tasks:
        if task['completed'] !=True:
            pending.append(task)

    return pending
@tool
def get_completed_task(runtime:ToolRuntime)->list:
    """Extract all the completed tasks"""
    tasks = runtime.state.get("tasks", [])
    completed = []
    for task in tasks:
        if task['completed'] ==True:
            completed.append(task)
    return completed

@tool 
def add_task_tool(title:str, runtime:ToolRuntime) -> Command:
    """Add a new task to the task manager"""
    tasks = runtime.state.get('tasks', [])
    task_id = len(tasks) + 1
    completion = False
    new_task = {"id": task_id, 
            "title": title, 
            "completed": completion
            }    
    updated_tasks = tasks + [new_task]
    return Command(
        update={
            "tasks": updated_tasks,
            "messages": [
                ToolMessage(
                    content=f"Successfully added task {title}",
                    tool_call_id = runtime.tool_call_id
                )
            ]
        }
    )

@tool 
def complete_task_node(task_id:int, runtime:ToolRuntime) -> Command:
    """Mark a task as completed after Human Approval"""
    tasks = runtime.state.get("tasks", [])
    updated_task = tasks.copy()
    for index, task in enumerate(tasks):
        if task['id'] == task_id:
            if task['completed']:
                return Command(
                    update={
                    "messages": [
                        ToolMessage(
                            content =f"Task {task_id} is already completed!",
                            tool_call_id = runtime.tool_call_id
                  )
                  ]  }
                    
               )  
            approval = interrupt(f"Do you want to mark {task['title']} as completed")
            if approval:
                copied = task.copy()
                copied['completed'] = True
                updated_task[index]= copied
                return Command(
                    update={
                    "tasks": updated_task,
                    "messages": [
                        ToolMessage(
                            content=f"Task {task_id} completed successfully",
                            tool_call_id = runtime.tool_call_id
                            )
                        ],
                    "history": [f"Completed task {task_id}"]
                    }
                )
            return  Command(
                update={
                    "messages": [
                        ToolMessage(
                            content=f"Completion of task for {task_id} was rejected by user",
                            tool_call_id = runtime.tool_call_id
                        )
                    ]
                }
            )
    return Command(
            update={
            "messages": [
                ToolMessage(
                    content =f"Task id: {task_id} doesn't exist ",
                    tool_call_id = runtime.tool_call_id
            )
            ]  }
            
        )  
        
            

    
tool_node = ToolNode([get_all_tasks, get_completed_task, get_pending_task, add_task_tool, complete_task_node])
llm = ChatOllama(model = "qwen3:4b")
custom_tools = [get_all_tasks, get_completed_task, get_pending_task, add_task_tool, complete_task_node]
llm_with_tools = llm.bind_tools(custom_tools)

def assistant_node(state:TaskState) -> dict:
    messages = state['messages']
    response = llm_with_tools.invoke(messages)
    return{
        "messages": [response]
    }


checkpointer = InMemorySaver()
config = {"configurable": {"thread_id": "1"}}
new_graph = StateGraph(TaskState)

new_graph.add_node("count_completed", count_completed)
new_graph.add_node("pending_count", pending_count)
new_graph.add_node("total_count", total_count)
new_graph.add_node("generate_summary", generate_report)

new_graph.add_edge(START, "count_completed")
new_graph.add_edge(START,"pending_count")
new_graph.add_edge(START,"total_count")
new_graph.add_edge(["count_completed",  "pending_count",
                    "total_count"],"generate_summary")



new_agent = new_graph.compile(checkpointer=checkpointer)

graph = StateGraph(TaskState)
graph.add_node("add_task", add_task)
graph.add_node("list_task", list_task)
graph.add_node("complete", update_task)
graph.add_node("approve", approval_node)
graph.add_node("summary", new_agent)
graph.add_node("assist", assistant_node)
graph.add_node("tools", tool_node)

graph.add_conditional_edges(
    START,
    route_action,
    {
        "add_task_action": "add_task",
        "list_task_action": "list_task",
        "complete_task_action": "approve",
        "generate_summary": "summary",
        "go_to_assistant":"assist",
        END:END
    }
)
graph.add_conditional_edges(
    "assist",
    tools_condition,{
        "tools": "tools", "__end__":END
    }
)
graph.add_edge("tools", "assist")
graph.add_edge("add_task", END)
graph.add_edge("list_task", END)
graph.add_edge("complete", END)
graph.add_edge("summary", END)



agent = graph.compile(checkpointer=checkpointer)



result = new_agent.invoke({
    "tasks": [
        {"id": 1, "title": "Learn Python", "completed": True},
        {"id": 2, "title": "Learn Docker", "completed": False},
        {"id": 3, "title": "Learn Rust", "completed": False}
    ]
}, config=config)

print(result['response'])
result = agent.invoke({
    "action":"chat",
    "messages": [
        HumanMessage(content="Add a task to Learn CUDA")
    ]
}, config=config)


result = agent.invoke({
    "action": "chat",
    "messages": [
        HumanMessage(content="What are my pending tasks?")
    ]
}, config=config)


result = agent.invoke(
    Command(resume=True),
    config=config
)

result = agent.invoke({
    "action": "chat",
    "messages": [
        HumanMessage(content="Complete task 2")
    ]
}, config=config)


result = agent.invoke(
    Command(resume=True),
    config=config
)

for message in result["messages"]:
    message.pretty_print()
print(result["messages"][-1].content)
print(result["tasks"])

