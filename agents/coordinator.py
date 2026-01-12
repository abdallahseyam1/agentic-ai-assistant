"""
Coordinator Agent - Routes tasks to specialized agents
"""
from typing import TypedDict, Annotated, Sequence
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
import operator

import sys
sys.path.append('..')
from config import LLM_MODEL, TEMPERATURE, MAX_ITERATIONS


class AgentState(TypedDict):
    """State shared between agents"""
    messages: Annotated[Sequence[BaseMessage], operator.add]
    task: str
    research_results: str
    analysis_results: str
    final_report: str
    current_agent: str
    iteration: int


class CoordinatorAgent:
    """
    Main coordinator that orchestrates the multi-agent workflow.
    Routes tasks to appropriate specialized agents.
    """
    
    def __init__(self):
        self.llm = ChatOpenAI(
            model=LLM_MODEL,
            temperature=TEMPERATURE
        )
        self.workflow = self._build_workflow()
    
    def _build_workflow(self) -> StateGraph:
        """Build the agent workflow graph"""
        workflow = StateGraph(AgentState)
        
        # Add nodes for each agent
        workflow.add_node("coordinator", self._coordinate)
        workflow.add_node("researcher", self._research)
        workflow.add_node("analyst", self._analyze)
        workflow.add_node("writer", self._write)
        
        # Set entry point
        workflow.set_entry_point("coordinator")
        
        # Add conditional edges
        workflow.add_conditional_edges(
            "coordinator",
            self._route_task,
            {
                "research": "researcher",
                "analyze": "analyst",
                "write": "writer",
                "complete": END
            }
        )
        
        # Add edges back to coordinator
        workflow.add_edge("researcher", "coordinator")
        workflow.add_edge("analyst", "coordinator")
        workflow.add_edge("writer", "coordinator")
        
        return workflow.compile()
    
    def _coordinate(self, state: AgentState) -> AgentState:
        """Coordinate the workflow and decide next steps"""
        messages = state["messages"]
        task = state.get("task", "")
        
        # Determine what needs to be done next
        coordination_prompt = f"""
        You are a coordinator agent managing a research and analysis workflow.
        
        Current task: {task}
        Research completed: {'Yes' if state.get('research_results') else 'No'}
        Analysis completed: {'Yes' if state.get('analysis_results') else 'No'}
        Report written: {'Yes' if state.get('final_report') else 'No'}
        
        Decide the next step:
        - If research is needed, respond with: NEXT: research
        - If analysis is needed (after research), respond with: NEXT: analyze
        - If report writing is needed (after analysis), respond with: NEXT: write
        - If everything is complete, respond with: NEXT: complete
        """
        
        response = self.llm.invoke([HumanMessage(content=coordination_prompt)])
        
        return {
            **state,
            "messages": [response],
            "current_agent": "coordinator",
            "iteration": state.get("iteration", 0) + 1
        }
    
    def _route_task(self, state: AgentState) -> str:
        """Route to the appropriate agent based on coordinator decision"""
        if state.get("iteration", 0) >= MAX_ITERATIONS:
            return "complete"
        
        if not state.get("research_results"):
            return "research"
        elif not state.get("analysis_results"):
            return "analyze"
        elif not state.get("final_report"):
            return "write"
        else:
            return "complete"
    
    def _research(self, state: AgentState) -> AgentState:
        """Research agent - gathers information"""
        research_prompt = f"""
        You are a research agent. Your task is to gather relevant information about:
        {state['task']}
        
        Provide comprehensive research findings with sources and key facts.
        """
        
        response = self.llm.invoke([HumanMessage(content=research_prompt)])
        
        return {
            **state,
            "messages": [response],
            "research_results": response.content,
            "current_agent": "researcher"
        }
    
    def _analyze(self, state: AgentState) -> AgentState:
        """Analysis agent - analyzes research findings"""
        analysis_prompt = f"""
        You are an analysis agent. Analyze the following research:
        
        {state['research_results']}
        
        Provide:
        1. Key insights and patterns
        2. Strengths and weaknesses
        3. Recommendations
        """
        
        response = self.llm.invoke([HumanMessage(content=analysis_prompt)])
        
        return {
            **state,
            "messages": [response],
            "analysis_results": response.content,
            "current_agent": "analyst"
        }
    
    def _write(self, state: AgentState) -> AgentState:
        """Writer agent - creates final report"""
        writing_prompt = f"""
        You are a professional report writer. Create a comprehensive report based on:
        
        Research: {state['research_results']}
        
        Analysis: {state['analysis_results']}
        
        Create a well-structured report with:
        - Executive Summary
        - Key Findings
        - Analysis
        - Recommendations
        - Conclusion
        """
        
        response = self.llm.invoke([HumanMessage(content=writing_prompt)])
        
        return {
            **state,
            "messages": [response],
            "final_report": response.content,
            "current_agent": "writer"
        }
    
    async def run(self, task: str) -> str:
        """Execute the multi-agent workflow"""
        initial_state: AgentState = {
            "messages": [HumanMessage(content=task)],
            "task": task,
            "research_results": "",
            "analysis_results": "",
            "final_report": "",
            "current_agent": "coordinator",
            "iteration": 0
        }
        
        final_state = await self.workflow.ainvoke(initial_state)
        return final_state.get("final_report", "No report generated")


# Example usage
if __name__ == "__main__":
    import asyncio
    
    coordinator = CoordinatorAgent()
    result = asyncio.run(coordinator.run(
        "Research the latest trends in AI-powered customer service"
    ))
    print(result)
