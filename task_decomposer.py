"""
Task Decomposer: Hierarchical task breakdown from goals to sub-tasks.
Supports DAG visualization (Mermaid) and progress tracking.
"""

import uuid
import json
import time
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Any, Set, Tuple
from pathlib import Path
from enum import Enum
from collections import defaultdict
import threading


class TaskStatus(Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    BLOCKED = "blocked"
    CANCELLED = "cancelled"
    SKIPPED = "skipped"


class TaskLevel(Enum):
    GOAL = "goal"           # Top-level objective
    MILESTONE = "milestone" # Major checkpoint
    TASK = "task"           # Actionable work item
    SUBTASK = "subtask"     # Granular step


@dataclass
class Task:
    """Represents a task at any level of the hierarchy."""
    task_id: str
    title: str
    description: str = ""
    level: TaskLevel = TaskLevel.TASK
    parent_id: Optional[str] = None
    dependencies: List[str] = field(default_factory=list)  # Task IDs that must complete first
    status: TaskStatus = TaskStatus.PENDING
    assignee: Optional[str] = None
    estimated_hours: float = 0.0
    actual_hours: float = 0.0
    tags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    
    # Computed fields (not serialized)
    children: List["Task"] = field(default_factory=list, repr=False)
    depth: int = 0
    
    def to_dict(self, include_children: bool = False) -> Dict[str, Any]:
        data = asdict(self)
        data["level"] = self.level.value
        data["status"] = self.status.value
        # Don't serialize children to avoid recursion
        data.pop("children", None)
        data.pop("depth", None)
        return data
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Task":
        data = data.copy()
        data["level"] = TaskLevel(data.get("level", "task"))
        data["status"] = TaskStatus(data.get("status", "pending"))
        return cls(**data)
    
    @property
    def is_complete(self) -> bool:
        return self.status == TaskStatus.COMPLETED
    
    @property
    def is_active(self) -> bool:
        return self.status == TaskStatus.IN_PROGRESS
    
    @property
    def can_start(self) -> bool:
        return self.status == TaskStatus.PENDING
    
    def add_child(self, child: "Task"):
        """Add a child task."""
        child.parent_id = self.task_id
        child.depth = self.depth + 1
        self.children.append(child)
    
    def get_all_descendants(self) -> List["Task"]:
        """Get all descendant tasks."""
        descendants = []
        for child in self.children:
            descendants.append(child)
            descendants.extend(child.get_all_descendants())
        return descendants
    
    def get_completion_percentage(self) -> float:
        """Get completion percentage including subtasks."""
        if not self.children:
            return 100.0 if self.is_complete else 0.0
        
        total = len(self.children)
        completed = sum(1 for c in self.children if c.is_complete)
        return (completed / total * 100) if total > 0 else 0.0


@dataclass
class TaskDecomposition:
    """Complete task decomposition with goals, milestones, tasks, subtasks."""
    goal: Task
    milestones: List[Task] = field(default_factory=list)
    tasks: List[Task] = field(default_factory=list)
    subtasks: List[Task] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def get_all_tasks(self) -> List[Task]:
        """Get all tasks in flat list."""
        all_tasks = [self.goal]
        all_tasks.extend(self.milestones)
        all_tasks.extend(self.tasks)
        all_tasks.extend(self.subtasks)
        return all_tasks
    
    def get_task_by_id(self, task_id: str) -> Optional[Task]:
        """Find task by ID."""
        for task in self.get_all_tasks():
            if task.task_id == task_id:
                return task
        return None
    
    def get_ready_tasks(self) -> List[Task]:
        """Get tasks that can be started (dependencies met)."""
        ready = []
        completed_ids = {t.task_id for t in self.get_all_tasks() if t.is_complete}
        
        for task in self.get_all_tasks():
            if task.can_start:
                deps_met = all(dep_id in completed_ids for dep_id in task.dependencies)
                if deps_met:
                    ready.append(task)
        
        return ready
    
    def get_blocked_tasks(self) -> List[Task]:
        """Get tasks that are blocked by incomplete dependencies."""
        blocked = []
        completed_ids = {t.task_id for t in self.get_all_tasks() if t.is_complete}
        
        for task in self.get_all_tasks():
            if task.can_start:
                deps_met = all(dep_id in completed_ids for dep_id in task.dependencies)
                if not deps_met:
                    blocked.append(task)
        
        return blocked
    
    def get_progress(self) -> Dict[str, Any]:
        """Get overall progress statistics."""
        all_tasks = self.get_all_tasks()
        total = len(all_tasks)
        completed = sum(1 for t in all_tasks if t.is_complete)
        in_progress = sum(1 for t in all_tasks if t.is_active)
        pending = sum(1 for t in all_tasks if t.can_start)
        blocked = len(self.get_blocked_tasks())
        
        by_level = {}
        for level in TaskLevel:
            level_tasks = [t for t in all_tasks if t.level == level]
            if level_tasks:
                level_completed = sum(1 for t in level_tasks if t.is_complete)
                by_level[level.value] = {
                    "total": len(level_tasks),
                    "completed": level_completed,
                    "percentage": (level_completed / len(level_tasks) * 100) if level_tasks else 0
                }
        
        return {
            "total_tasks": total,
            "completed": completed,
            "in_progress": in_progress,
            "pending": pending,
            "blocked": blocked,
            "overall_percentage": (completed / total * 100) if total > 0 else 0,
            "by_level": by_level
        }
    
    def to_mermaid(self, show_status: bool = True, 
                   max_depth: int = 4) -> str:
        """Generate Mermaid diagram for task hierarchy."""
        lines = ["graph TD"]
        
        # Style definitions
        lines.append("    classDef goal fill:#1f77b4,color:#fff,stroke:#333,stroke-width:2px;")
        lines.append("    classDef milestone fill:#ff7f0e,color:#fff,stroke:#333,stroke-width:2px;")
        lines.append("    classDef task fill:#2ca02c,color:#fff,stroke:#333,stroke-width:1px;")
        lines.append("    classDef subtask fill:#d62728,color:#fff,stroke:#333,stroke-width:1px,stroke-dasharray: 5 5;")
        lines.append("    classDef completed fill:#90EE90,color:#333,stroke:#333;")
        lines.append("    classDef inprogress fill:#FFD700,color:#333,stroke:#333;")
        lines.append("    classDef blocked fill:#FF6B6B,color:#fff,stroke:#333;")
        lines.append("    classDef pending fill:#E0E0E0,color:#333,stroke:#333;")
        
        all_tasks = self.get_all_tasks()
        task_map = {t.task_id: t for t in all_tasks}
        
        # Add nodes
        for task in all_tasks:
            if task.depth >= max_depth:
                continue
            
            # Create node ID (sanitize)
            node_id = task.task_id.replace("-", "_")
            
            # Label
            status_icon = ""
            if show_status:
                if task.is_complete:
                    status_icon = " ✓"
                elif task.is_active:
                    status_icon = " ◐"
                elif task.status == TaskStatus.BLOCKED:
                    status_icon = " ⊘"
            
            label = f"{task.title}{status_icon}"
            # Escape quotes
            label = label.replace('"', '\\"')
            
            lines.append(f'    {node_id}["{label}"]')
            
            # Class
            level_class = task.level.value
            status_class = task.status.value
            lines.append(f"    class {node_id} {level_class} {status_class};")
        
        # Add edges (parent -> child)
        for task in all_tasks:
            if task.parent_id and task.parent_id in task_map:
                parent = task_map[task.parent_id]
                if parent.depth < max_depth and task.depth < max_depth:
                    parent_id = parent.task_id.replace("-", "_")
                    node_id = task.task_id.replace("-", "_")
                    lines.append(f"    {parent_id} --> {node_id}")
        
        # Add dependency edges (dashed)
        for task in all_tasks:
            for dep_id in task.dependencies:
                if dep_id in task_map:
                    dep = task_map[dep_id]
                    if dep.depth < max_depth and task.depth < max_depth:
                        dep_node = dep.task_id.replace("-", "_")
                        node_id = task.task_id.replace("-", "_")
                        lines.append(f"    {dep_node} -.-> {node_id}")
        
        return "\n".join(lines)
    
    def to_json(self, indent: int = 2) -> str:
        """Serialize to JSON."""
        data = {
            "goal": self.goal.to_dict(),
            "milestones": [m.to_dict() for m in self.milestones],
            "tasks": [t.to_dict() for t in self.tasks],
            "subtasks": [s.to_dict() for s in self.subtasks],
            "metadata": self.metadata
        }
        return json.dumps(data, indent=indent)
    
    @classmethod
    def from_json(cls, json_str: str) -> "TaskDecomposition":
        """Deserialize from JSON."""
        data = json.loads(json_str)
        
        goal = Task.from_dict(data["goal"])
        milestones = [Task.from_dict(m) for m in data.get("milestones", [])]
        tasks = [Task.from_dict(t) for t in data.get("tasks", [])]
        subtasks = [Task.from_dict(s) for s in data.get("subtasks", [])]
        metadata = data.get("metadata", {})
        
        # Rebuild hierarchy
        all_tasks = [goal] + milestones + tasks + subtasks
        task_map = {t.task_id: t for t in all_tasks}
        
        for task in all_tasks:
            if task.parent_id and task.parent_id in task_map:
                parent = task_map[task.parent_id]
                parent.add_child(task)
        
        return cls(goal=goal, milestones=milestones, tasks=tasks, 
                   subtasks=subtasks, metadata=metadata)


class TaskDecomposer:
    """
    Decomposes high-level goals into hierarchical tasks.
    Supports AI-assisted decomposition and manual editing.
    """
    
    def __init__(self, llm_provider: Optional[Callable] = None):
        self.llm_provider = llm_provider
        self.decompositions: Dict[str, TaskDecomposition] = {}
        self._lock = threading.Lock()
    
    def create_goal(self, title: str, description: str = "", 
                    metadata: Optional[Dict[str, Any]] = None) -> Task:
        """Create a top-level goal."""
        return Task(
            task_id=f"goal_{uuid.uuid4().hex[:8]}",
            title=title,
            description=description,
            level=TaskLevel.GOAL,
            metadata=metadata or {}
        )
    
    def decompose_goal(self, goal: Task, 
                       context: Optional[str] = None,
                       max_milestones: int = 5,
                       max_tasks_per_milestone: int = 8,
                       max_subtasks_per_task: int = 5) -> TaskDecomposition:
        """Decompose a goal into milestones, tasks, and subtasks."""
        
        if self.llm_provider:
            return self._decompose_with_llm(goal, context, max_milestones, 
                                           max_tasks_per_milestone, max_subtasks_per_task)
        else:
            return self._decompose_heuristic(goal, max_milestones, 
                                            max_tasks_per_milestone, max_subtasks_per_task)
    
    def _decompose_heuristic(self, goal: Task,
                            max_milestones: int,
                            max_tasks_per_milestone: int,
                            max_subtasks_per_task: int) -> TaskDecomposition:
        """Heuristic decomposition without LLM."""
        
        # Create default milestones based on goal keywords
        milestones = self._generate_milestones(goal, max_milestones)
        
        # Create tasks for each milestone
        tasks = []
        for milestone in milestones:
            milestone_tasks = self._generate_tasks_for_milestone(
                milestone, goal, max_tasks_per_milestone
            )
            tasks.extend(milestone_tasks)
        
        # Create subtasks for each task
        subtasks = []
        for task in tasks:
            task_subtasks = self._generate_subtasks_for_task(
                task, max_subtasks_per_task
            )
            subtasks.extend(task_subtasks)
        
        # Build hierarchy
        for milestone in milestones:
            goal.add_child(milestone)
        
        task_map = {t.task_id: t for t in tasks}
        for task in tasks:
            # Find parent milestone (first dependency that's a milestone)
            for dep_id in task.dependencies:
                if dep_id in task_map:
                    continue
                # Check milestones
                for ms in milestones:
                    if ms.task_id == dep_id:
                        ms.add_child(task)
                        break
        
        for subtask in subtasks:
            for dep_id in subtask.dependencies:
                if dep_id in task_map:
                    task_map[dep_id].add_child(subtask)
                    break
        
        decomposition = TaskDecomposition(
            goal=goal,
            milestones=milestones,
            tasks=tasks,
            subtasks=subtasks,
            metadata={
                "decomposed_at": time.time(),
                "method": "heuristic"
            }
        )
        
        with self._lock:
            self.decompositions[goal.task_id] = decomposition
        
        return decomposition
    
    def _generate_milestones(self, goal: Task, max_count: int) -> List[Task]:
        """Generate milestones from goal."""
        # Default milestones for software projects
        default_milestones = [
            ("Planning & Design", "Define requirements, architecture, and approach"),
            ("Core Implementation", "Build core functionality and features"),
            ("Testing & Quality", "Write tests, run linting, ensure quality"),
            ("Documentation & Polish", "Document code, create guides, final review"),
            ("Deployment & Release", "Deploy to production, monitor, iterate")
        ]
        
        milestones = []
        for i, (title, desc) in enumerate(default_milestones[:max_count]):
            ms = Task(
                task_id=f"ms_{uuid.uuid4().hex[:8]}",
                title=title,
                description=desc,
                level=TaskLevel.MILESTONE,
                parent_id=goal.task_id,
                estimated_hours=8.0
            )
            milestones.append(ms)
        
        # Add dependencies (sequential)
        for i in range(1, len(milestones)):
            milestones[i].dependencies.append(milestones[i-1].task_id)
        
        return milestones
    
    def _generate_tasks_for_milestone(self, milestone: Task, 
                                      goal: Task, max_count: int) -> List[Task]:
        """Generate tasks for a milestone."""
        # Task templates based on milestone title
        task_templates = {
            "Planning & Design": [
                ("Requirements Analysis", "Analyze and document requirements"),
                ("Architecture Design", "Design system architecture"),
                ("Tech Stack Selection", "Choose technologies and frameworks"),
                ("API Design", "Design API contracts"),
                ("Database Schema", "Design data models"),
                ("UI/UX Mockups", "Create wireframes and mockups"),
            ],
            "Core Implementation": [
                ("Project Setup", "Initialize project structure and config"),
                ("Core Module Implementation", "Implement core business logic"),
                ("API Endpoints", "Build REST/GraphQL endpoints"),
                ("Database Integration", "Set up ORM and migrations"),
                ("Authentication", "Implement auth and authorization"),
                ("Business Logic", "Implement domain logic"),
            ],
            "Testing & Quality": [
                ("Unit Tests", "Write unit tests for core modules"),
                ("Integration Tests", "Write integration tests"),
                ("Linting & Formatting", "Configure and run linters"),
                ("Type Checking", "Run type checker"),
                ("Performance Tests", "Benchmark critical paths"),
                ("Security Audit", "Run security scans"),
            ],
            "Documentation & Polish": [
                ("API Documentation", "Generate API docs"),
                ("User Guide", "Write user documentation"),
                ("Developer Guide", "Write contributing guide"),
                ("Code Comments", "Add docstrings and comments"),
                ("Changelog", "Update changelog"),
                ("README", "Update project README"),
            ],
            "Deployment & Release": [
                ("CI/CD Pipeline", "Set up CI/CD"),
                ("Staging Deploy", "Deploy to staging"),
                ("Production Deploy", "Deploy to production"),
                ("Monitoring Setup", "Configure monitoring"),
                ("Rollback Plan", "Document rollback procedures"),
                ("Release Notes", "Write release notes"),
            ]
        }
        
        templates = task_templates.get(milestone.title, [
            ("Task 1", "First task"),
            ("Task 2", "Second task"),
            ("Task 3", "Third task"),
        ])
        
        tasks = []
        for i, (title, desc) in enumerate(templates[:max_count]):
            task = Task(
                task_id=f"task_{uuid.uuid4().hex[:8]}",
                title=title,
                description=desc,
                level=TaskLevel.TASK,
                parent_id=milestone.task_id,
                dependencies=[milestone.task_id],
                estimated_hours=4.0,
                tags=[milestone.title.lower().replace(" & ", "_").replace(" ", "_")]
            )
            tasks.append(task)
        
        # Add sequential dependencies within milestone
        for i in range(1, len(tasks)):
            tasks[i].dependencies.append(tasks[i-1].task_id)
        
        return tasks
    
    def _generate_subtasks_for_task(self, task: Task, max_count: int) -> List[Task]:
        """Generate subtasks for a task."""
        # Generic subtasks
        subtask_templates = [
            ("Research & Planning", "Research approach and plan implementation"),
            ("Implementation", "Write the actual code"),
            ("Code Review", "Self-review or peer review"),
            ("Testing", "Write and run tests"),
            ("Documentation", "Update relevant documentation"),
        ]
        
        subtasks = []
        for i, (title, desc) in enumerate(subtask_templates[:max_count]):
            subtask = Task(
                task_id=f"sub_{uuid.uuid4().hex[:8]}",
                title=f"{task.title}: {title}",
                description=desc,
                level=TaskLevel.SUBTASK,
                parent_id=task.task_id,
                dependencies=[task.task_id],
                estimated_hours=1.0,
                tags=task.tags
            )
            subtasks.append(subtask)
        
        # Sequential dependencies
        for i in range(1, len(subtasks)):
            subtasks[i].dependencies.append(subtasks[i-1].task_id)
        
        return subtasks
    
    def _decompose_with_llm(self, goal: Task, context: Optional[str],
                           max_milestones: int, max_tasks_per_milestone: int,
                           max_subtasks_per_task: int) -> TaskDecomposition:
        """Decompose using LLM (placeholder for actual implementation)."""
        # This would call the LLM provider with a structured prompt
        # For now, fall back to heuristic
        return self._decompose_heuristic(goal, max_milestones, 
                                        max_tasks_per_milestone, max_subtasks_per_task)
    
    def add_task(self, decomposition_id: str, parent_id: str,
                 title: str, description: str = "",
                 level: TaskLevel = TaskLevel.TASK,
                 dependencies: Optional[List[str]] = None,
                 **kwargs) -> Optional[Task]:
        """Add a task to an existing decomposition."""
        with self._lock:
            decomp = self.decompositions.get(decomposition_id)
        
        if not decomp:
            return None
        
        parent = decomp.get_task_by_id(parent_id)
        if not parent:
            return None
        
        task = Task(
            task_id=f"{level.value}_{uuid.uuid4().hex[:8]}",
            title=title,
            description=description,
            level=level,
            parent_id=parent_id,
            dependencies=dependencies or [parent_id],
            **kwargs
        )
        
        parent.add_child(task)
        
        # Add to appropriate list
        if level == TaskLevel.MILESTONE:
            decomp.milestones.append(task)
        elif level == TaskLevel.TASK:
            decomp.tasks.append(task)
        elif level == TaskLevel.SUBTASK:
            decomp.subtasks.append(task)
        
        return task
    
    def update_task_status(self, decomposition_id: str, task_id: str,
                           status: TaskStatus) -> bool:
        """Update task status."""
        with self._lock:
            decomp = self.decompositions.get(decomposition_id)
        
        if not decomp:
            return False
        
        task = decomp.get_task_by_id(task_id)
        if not task:
            return False
        
        old_status = task.status
        task.status = status
        task.updated_at = time.time()
        
        if status == TaskStatus.IN_PROGRESS and old_status == TaskStatus.PENDING:
            task.started_at = time.time()
        elif status == TaskStatus.COMPLETED and old_status != TaskStatus.COMPLETED:
            task.completed_at = time.time()
        
        return True
    
    def get_decomposition(self, decomposition_id: str) -> Optional[TaskDecomposition]:
        """Get a decomposition by ID."""
        with self._lock:
            return self.decompositions.get(decomposition_id)
    
    def export_mermaid(self, decomposition_id: str, 
                       output_file: Optional[str] = None) -> str:
        """Export decomposition as Mermaid diagram."""
        decomp = self.get_decomposition(decomposition_id)
        if not decomp:
            return ""
        
        mermaid = decomp.to_mermaid()
        
        if output_file:
            with open(output_file, "w") as f:
                f.write(mermaid)
        
        return mermaid
    
    def export_json(self, decomposition_id: str,
                    output_file: Optional[str] = None) -> str:
        """Export decomposition as JSON."""
        decomp = self.get_decomposition(decomposition_id)
        if not decomp:
            return ""
        
        json_str = decomp.to_json()
        
        if output_file:
            with open(output_file, "w") as f:
                f.write(json_str)
        
        return json_str


def create_task_hierarchy(goal_title: str, goal_description: str = "",
                         llm_provider: Optional[Callable] = None) -> TaskDecomposition:
    """Convenience function to create a full task hierarchy from a goal."""
    decomposer = TaskDecomposer(llm_provider)
    goal = decomposer.create_goal(goal_title, goal_description)
    return decomposer.decompose_goal(goal)


if __name__ == "__main__":
    # Demo
    print("Task Decomposer Demo")
    print("="*60)
    
    # Create decomposition
    decomposer = TaskDecomposer()
    goal = decomposer.create_goal(
        "Build a REST API for Todo App",
        "Create a complete REST API with CRUD operations, auth, and tests"
    )
    
    decomp = decomposer.decompose_goal(goal)
    
    # Show progress
    progress = decomp.get_progress()
    print(f"\nProgress: {progress['overall_percentage']:.1f}%")
    print(f"Total: {progress['total_tasks']}, Completed: {progress['completed']}")
    print(f"By Level: {progress['by_level']}")
    
    # Show ready tasks
    ready = decomp.get_ready_tasks()
    print(f"\nReady to start ({len(ready)}):")
    for task in ready[:5]:
        print(f"  - {task.title} ({task.level.value})")
    
    # Generate Mermaid
    print("\nMermaid Diagram:")
    print(decomp.to_mermaid(max_depth=3))
    
    # Save
    decomposer.export_mermaid(goal.task_id, "task_hierarchy.mmd")
    decomposer.export_json(goal.task_id, "task_hierarchy.json")
    print("\nSaved to task_hierarchy.mmd and task_hierarchy.json")