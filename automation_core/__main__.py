#!/usr/bin/env python3
"""
Kilo-Swarm Automation Core - CLI Entry Point

Main CLI for the automation core system.
Provides unified access to all automation capabilities.
"""

import sys
import asyncio
import argparse
import json
import logging
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from automation_core.automation import (
    KiloSwarmAutomation,
    get_automation,
    achieve_sync,
    PlanningStrategy
)
from automation_core.config import AutomationConfig, get_config, main as config_main
from automation_core.registry import ToolRegistry, get_registry, main as registry_main
from automation_core.memory import AgentMemory, get_memory, main as memory_main
from automation_core.budget import BudgetManager, get_budget_manager, main as budget_main
from automation_core.observability import Observability, get_observability, main as obs_main
from automation_core.planner import AutoPlanner, get_planner, main as planner_main
from automation_core.executor import AutoExecutor, get_executor, main as executor_main
from automation_core.mcp_auto import MCPAutoDiscovery, get_mcp_auto, main as mcp_main


def setup_logging(level: str = "INFO") -> None:
    """Setup logging configuration."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )


def create_parser() -> argparse.ArgumentParser:
    """Create the main argument parser."""
    parser = argparse.ArgumentParser(
        prog="kilo-swarm",
        description="Kilo-Swarm Automation Core - Unified AI orchestration platform",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  kilo-swarm achieve "build a REST API with authentication"
  kilo-swarm plan "refactor legacy authentication module"
  kilo-swarm status
  kilo-swarm history --limit 10
  kilo-swarm recall "database migration"
  kilo-swarm mcp list
  kilo-swarm config show
        """
    )
    
    parser.add_argument(
        '--config', '-c',
        help='Path to automation config file',
        default=None
    )
    parser.add_argument(
        '--log-level', '-l',
        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
        default='INFO',
        help='Set logging level'
    )
    parser.add_argument(
        '--json', '-j',
        action='store_true',
        help='Output as JSON'
    )
    parser.add_argument(
        '--version', '-v',
        action='version',
        version='kilo-swarm-automation-core 1.0.0'
    )
    
    subparsers = parser.add_subparsers(dest='command', required=True, metavar='COMMAND')
    
    # ==================== achieve ====================
    achieve_parser = subparsers.add_parser(
        'achieve',
        help='Achieve a goal end-to-end (plan + execute + learn)',
        description='Create a plan, execute it, and learn from the results'
    )
    achieve_parser.add_argument('goal', help='Natural language goal description')
    achieve_parser.add_argument('--files', '-f', nargs='*', help='Context files to include')
    achieve_parser.add_argument(
        '--strategy', '-s',
        choices=[s.value for s in PlanningStrategy],
        default='least_to_most',
        help='Planning strategy to use'
    )
    achieve_parser.add_argument(
        '--stream',
        action='store_true',
        help='Stream step results as they complete'
    )
    achieve_parser.add_argument(
        '--timeout',
        type=int,
        default=3600,
        help='Maximum execution time in seconds'
    )
    
    # ==================== plan ====================
    plan_parser = subparsers.add_parser(
        'plan',
        help='Create an execution plan without executing',
        description='Generate a validated plan with cost estimates and risk assessment'
    )
    plan_parser.add_argument('goal', help='Natural language goal description')
    plan_parser.add_argument('--files', '-f', nargs='*', help='Context files to include')
    plan_parser.add_argument(
        '--strategy', '-s',
        choices=[s.value for s in PlanningStrategy],
        default='least_to_most',
        help='Planning strategy to use'
    )
    plan_parser.add_argument(
        '--template',
        choices=['coding', 'analysis', 'deployment', 'research'],
        help='Use a predefined plan template'
    )
    plan_parser.add_argument(
        '--json', '-j',
        action='store_true',
        help='Output as JSON'
    )
    
    # ==================== status ====================
    status_parser = subparsers.add_parser(
        'status',
        help='Show overall system status'
    )
    status_parser.add_argument(
        '--json', '-j',
        action='store_true',
        help='Output as JSON'
    )
    
    # ==================== history ====================
    history_parser = subparsers.add_parser(
        'history',
        help='Show execution history'
    )
    history_parser.add_argument(
        '--limit', '-n',
        type=int,
        default=20,
        help='Maximum number of entries to show'
    )
    history_parser.add_argument(
        '--json', '-j',
        action='store_true',
        help='Output as JSON'
    )
    
    # ==================== recall ====================
    recall_parser = subparsers.add_parser(
        'recall',
        help='Recall similar past executions'
    )
    recall_parser.add_argument('goal', help='Goal to search for')
    recall_parser.add_argument(
        '--limit', '-n',
        type=int,
        default=10,
        help='Maximum results to return'
    )
    recall_parser.add_argument(
        '--json', '-j',
        action='store_true',
        help='Output as JSON'
    )
    
    # ==================== metrics ====================
    metrics_parser = subparsers.add_parser(
        'metrics',
        help='Show system metrics and statistics'
    )
    metrics_parser.add_argument(
        '--json', '-j',
        action='store_true',
        help='Output as JSON'
    )
    
    # ==================== mcp ====================
    mcp_parser = subparsers.add_parser(
        'mcp',
        help='Manage MCP servers',
        description='Start, stop, and monitor MCP servers'
    )
    mcp_subparsers = mcp_parser.add_subparsers(dest='mcp_command', required=True)
    
    mcp_subparsers.add_parser('list', help='List all configured MCP servers')
    mcp_start = mcp_subparsers.add_parser('start', help='Start an MCP server')
    mcp_start.add_argument('name', help='Server name')
    mcp_stop = mcp_subparsers.add_parser('stop', help='Stop an MCP server')
    mcp_stop.add_argument('name', help='Server name')
    mcp_restart = mcp_subparsers.add_parser('restart', help='Restart an MCP server')
    mcp_restart.add_argument('name', help='Server name')
    mcp_status = mcp_subparsers.add_parser('status', help='Show server status')
    mcp_status.add_argument('name', nargs='?', help='Server name (all if omitted)')
    
    # ==================== config ====================
    config_parser = subparsers.add_parser(
        'config',
        help='Manage automation configuration'
    )
    config_subparsers = config_parser.add_subparsers(dest='config_command', required=True)
    config_subparsers.add_parser('show', help='Show current configuration')
    config_subparsers.add_parser('validate', help='Validate configuration')
    config_set = config_subparsers.add_parser('set', help='Set configuration value')
    config_set.add_argument('key', help='Config key (dot notation)')
    config_set.add_argument('value', help='Config value')
    config_subparsers.add_parser('reset', help='Reset to defaults')
    
    # ==================== registry ====================
    registry_parser = subparsers.add_parser(
        'registry',
        help='Manage tool registry'
    )
    registry_subparsers = registry_parser.add_subparsers(dest='registry_command', required=True)
    registry_subparsers.add_parser('list', help='List all registered tools')
    registry_search = registry_subparsers.add_parser('search', help='Search tools')
    registry_search.add_argument('query', help='Search query')
    registry_subparsers.add_parser('stats', help='Show registry statistics')
    registry_subparsers.add_parser('export', help='Export tool schemas for LLM')
    
    # ==================== memory ====================
    memory_parser = subparsers.add_parser(
        'memory',
        help='Manage agent memory'
    )
    memory_subparsers = memory_parser.add_subparsers(dest='memory_command', required=True)
    memory_subparsers.add_parser('stats', help='Show memory statistics')
    memory_recall = memory_subparsers.add_parser('recall', help='Recall similar executions')
    memory_recall.add_argument('goal', help='Goal to search for')
    memory_subparsers.add_parser('patterns', help='Show learned patterns')
    memory_skills = memory_subparsers.add_parser('skills', help='Show skill effectiveness')
    memory_skills.add_argument('--tool', help='Specific tool name')
    
    # ==================== budget ====================
    budget_parser = subparsers.add_parser(
        'budget',
        help='Manage resource budgets'
    )
    budget_subparsers = budget_parser.add_subparsers(dest='budget_command', required=True)
    budget_subparsers.add_parser('status', help='Show budget status')
    budget_set = budget_subparsers.add_parser('set-limit', help='Set budget limit')
    budget_set.add_argument('type', help='Budget type (tokens_day, cost_day, etc.)')
    budget_set.add_argument('limit', type=float, help='Limit value')
    
    # ==================== observability ====================
    obs_parser = subparsers.add_parser(
        'observability',
        help='Manage observability'
    )
    obs_subparsers = obs_parser.add_subparsers(dest='obs_command', required=True)
    obs_subparsers.add_parser('metrics', help='Show metrics')
    obs_subparsers.add_parser('traces', help='Show traces')
    obs_subparsers.add_parser('dashboard', help='Show dashboard data')
    
    return parser


async def run_achieve(args, automation: KiloSwarmAutomation) -> None:
    """Run achieve command."""
    context = {"files": args.files or []}
    strategy = PlanningStrategy(args.strategy)
    
    if args.stream:
        print(f"Achieving goal (streaming): {args.goal}")
        async for step_result in automation.achieve_stream(args.goal, context, strategy):
            status = "[OK]" if step_result.success else "[FAIL]"
            print(f"  {status} {step_result.step_id}: {step_result.tool} ({step_result.duration_ms:.0f}ms)")
            if step_result.error:
                print(f"    Error: {step_result.error}")
    else:
        result = await automation.achieve(args.goal, context, strategy)
        
        if args.json:
            print(json.dumps({
                "goal": result.goal,
                "success": result.success,
                "steps": len(result.step_results),
                "total_tokens": result.total_tokens,
                "total_cost": result.total_cost,
                "duration_seconds": result.duration_seconds,
                "error": result.error,
                "step_results": [
                    {
                        "step_id": r.step_id,
                        "tool": r.tool,
                        "success": r.success,
                        "duration_ms": r.duration_ms,
                        "tokens_used": r.tokens_used,
                        "cost": r.cost,
                        "error": r.error
                    }
                    for r in result.step_results
                ]
            }, indent=2))
        else:
            status = "[OK] SUCCESS" if result.success else "[FAIL] FAILED"
            print(f"\n{status}")
            print(f"Goal: {result.goal}")
            print(f"Steps executed: {len(result.step_results)}")
            print(f"Total tokens: {result.total_tokens}")
            print(f"Total cost: ${result.total_cost:.4f}")
            print(f"Duration: {result.duration_seconds:.1f}s")
            if result.error:
                print(f"Error: {result.error}")


async def run_plan(args, automation: KiloSwarmAutomation) -> None:
    """Run plan command."""
    if args.template:
        plan = automation.planner.get_plan_template(args.template)
        if not plan:
            print(f"No template for type: {args.template}")
            return
    else:
        context = {"files": args.files or []}
        strategy = PlanningStrategy(args.strategy)
        plan = automation.plan(args.goal, context, strategy)
    
    if args.json:
        print(json.dumps(plan.to_dict(), indent=2), flush=True)
    else:
        print(f"Plan: {plan.id}")
        print(f"Goal: {plan.goal}")
        print(f"Steps: {len(plan.steps)}")
        print(f"Estimated tokens: {plan.estimated_total_tokens:,}")
        print(f"Estimated cost: ${plan.estimated_total_cost:.4f}")
        print(f"Estimated latency: {plan.estimated_total_latency_ms:,}ms")
        print(f"Risk level: {plan.risk_level.value}")
        print(f"Requires approval: {plan.requires_approval}")
        print()
        for step in plan.steps:
            deps = f" (depends: {', '.join(step.depends_on)})" if step.depends_on else ""
            risk = f" [{step.risk_level.value}]"
            print(f"  {step.id}: {step.tool}{deps}{risk}")
            print(f"    {step.description}")
            print(f"    Tokens: {step.estimated_tokens}, Cost: ${step.estimated_cost:.4f}, Latency: {step.estimated_latency_ms}ms")


async def run_status(args, automation: KiloSwarmAutomation) -> None:
    """Run status command."""
    status = automation.get_status()
    
    if args.json:
        print(json.dumps({
            "automation_id": status.automation_id,
            "status": status.status,
            "uptime_seconds": status.uptime_seconds,
            "active_executions": status.active_executions,
            "total_executions": status.total_executions,
            "components": status.components,
            "resource_usage": status.resource_usage
        }, indent=2, default=str))
    else:
        print(f"Kilo-Swarm Automation: {status.automation_id}")
        print(f"Status: {status.status}")
        print(f"Uptime: {status.uptime_seconds:.0f}s")
        print(f"Active executions: {status.active_executions}")
        print(f"Total executions: {status.total_executions}")
        print("Components:")
        for comp, state in status.components.items():
            indicator = "●" if state in ("ready", "running") else "○"
            print(f"  {indicator} {comp}: {state}")


async def run_history(args, automation: KiloSwarmAutomation) -> None:
    """Run history command."""
    history = automation.get_history(args.limit)
    
    if args.json:
        print(json.dumps([
            {
                "goal": r.goal,
                "success": r.success,
                "steps": len(r.step_results),
                "tokens": r.total_tokens,
                "cost": r.total_cost,
                "duration": r.duration_seconds,
                "error": r.error
            }
            for r in history
        ], indent=2))
    else:
        print(f"Execution History (last {len(history)}):")
        for i, r in enumerate(history, 1):
            status = "[OK]" if r.success else "[FAIL]"
            print(f"  {i}. {status} {r.goal[:70]}")
            print(f"     {r.duration_seconds:.1f}s, {r.total_tokens:,} tokens, ${r.total_cost:.4f}")
            if r.error:
                print(f"     Error: {r.error}")


async def run_recall(args, automation: KiloSwarmAutomation) -> None:
    """Run recall command."""
    results = automation.recall(args.goal, args.limit)
    
    if args.json:
        print(json.dumps(results, indent=2, default=str))
    else:
        print(f"Similar executions for: {args.goal}")
        for r in results:
            status = "✓" if r["success"] else "✗"
            print(f"  {status} {r['goal'][:70]} (similarity: {r.get('similarity_score', 0):.2f})")


async def run_metrics(args, automation: KiloSwarmAutomation) -> None:
    """Run metrics command."""
    metrics = automation.get_metrics()
    
    if args.json:
        print(json.dumps({
            "total_goals": metrics.total_goals,
            "successful_goals": metrics.successful_goals,
            "failed_goals": metrics.failed_goals,
            "success_rate": metrics.successful_goals / max(1, metrics.total_goals),
            "total_steps": metrics.total_steps_executed,
            "total_tokens": metrics.total_tokens_used,
            "total_cost": metrics.total_cost,
            "avg_execution_time": metrics.avg_execution_time,
            "tools_used": metrics.tools_used
        }, indent=2))
    else:
        print("System Metrics:")
        print(f"  Total goals: {metrics.total_goals}")
        print(f"  Successful: {metrics.successful_goals}")
        print(f"  Failed: {metrics.failed_goals}")
        print(f"  Success rate: {metrics.successful_goals/max(1,metrics.total_goals):.1%}")
        print(f"  Total steps: {metrics.total_steps_executed}")
        print(f"  Total tokens: {metrics.total_tokens_used:,}")
        print(f"  Total cost: ${metrics.total_cost:.4f}")
        print(f"  Avg execution time: {metrics.avg_execution_time:.1f}s")
        print("  Tools used:")
        for tool, count in sorted(metrics.tools_used.items(), key=lambda x: -x[1])[:10]:
            print(f"    {tool}: {count}")


async def run_mcp(args, automation: KiloSwarmAutomation) -> None:
    """Run mcp command."""
    if args.mcp_command == 'list':
        servers = automation.list_mcp_servers()
        if args.json:
            print(json.dumps(servers, indent=2))
        else:
            for s in servers:
                status_icon = "●" if s['status'] == 'running' else "○"
                print(f"  {status_icon} {s['name']} ({s['transport']}) - {s['status']}")
    
    elif args.mcp_command == 'start':
        await automation.initialize()
        result = await automation.start_mcp_server(args.name)
        print(f"Started {args.name}: {result}")
    
    elif args.mcp_command == 'stop':
        await automation.initialize()
        result = await automation.stop_mcp_server(args.name)
        print(f"Stopped {args.name}: {result}")
    
    elif args.mcp_command == 'restart':
        await automation.initialize()
        await automation.stop_mcp_server(args.name)
        await asyncio.sleep(1)
        result = await automation.start_mcp_server(args.name)
        print(f"Restarted {args.name}: {result}")
    
    elif args.mcp_command == 'status':
        if args.name:
            status = automation.mcp.get_server_status(args.name)
            if status:
                if args.json:
                    print(json.dumps({
                        "name": status.name,
                        "status": status.status,
                        "pid": status.pid,
                        "capabilities": status.capabilities,
                        "tools": status.tools,
                        "uptime": time.time() - status.start_time if status.start_time else 0
                    }, indent=2))
                else:
                    print(f"Server: {status.name}")
                    print(f"  Status: {status.status}")
                    print(f"  PID: {status.pid}")
                    print(f"  Capabilities: {status.capabilities}")
                    print(f"  Tools: {status.tools}")
            else:
                print(f"Server not found: {args.name}")
        else:
            servers = automation.list_mcp_servers()
            if args.json:
                print(json.dumps(servers, indent=2))
            else:
                for s in servers:
                    status_icon = "●" if s['status'] == 'running' else "○"
                    print(f"  {status_icon} {s['name']} ({s['transport']}) - {s['status']}")


async def run_config(args, automation: KiloSwarmAutomation) -> None:
    """Run config command."""
    config = automation.config
    
    if args.config_command == 'show':
        if args.json:
            print(json.dumps(config.to_dict(), indent=2))
        else:
            import yaml
            print(yaml.dump(config.to_dict(), default_flow_style=False))
    
    elif args.config_command == 'validate':
        errors = config.validate()
        if args.json:
            print(json.dumps({"valid": len(errors) == 0, "errors": errors}, indent=2))
        else:
            if errors:
                print("Validation errors:")
                for err in errors:
                    print(f"  - {err}")
            else:
                print("Configuration is valid!")
    
    elif args.config_command == 'set':
        # Set nested key using dot notation
        keys = args.key.split('.')
        data = config.to_dict()
        target = data
        for key in keys[:-1]:
            if key not in target:
                target[key] = {}
            target = target[key]
        
        try:
            value = json.loads(args.value)
        except json.JSONDecodeError:
            value = args.value
        
        target[keys[-1]] = value
        
        # Reload from modified dict
        new_config = AutomationConfig._from_dict(data)
        new_config._config_path = config._config_path
        new_config.save()
        print(f"Set {args.key} = {value}")
    
    elif args.config_command == 'reset':
        new_config = AutomationConfig()
        new_config._config_path = config._config_path
        new_config.save()
        print("Configuration reset to defaults")


async def run_registry(args, registry) -> None:
    """Run registry command."""
    if not registry._initialized:
        await registry.discover_all()
    
    if args.registry_command == 'list':
        tools = registry.list_tools()
        if args.json:
            print(json.dumps([t.to_dict() for t in tools], indent=2))
        else:
            for tool in tools:
                caps = ", ".join(c.value for c in tool.capabilities)
                print(f"  {tool.name} ({tool.source.value}) - {tool.description}")
    
    elif args.registry_command == 'search':
        tools = registry.find_tools(query=args.query, limit=20)
        if args.json:
            print(json.dumps([t.to_dict() for t in tools], indent=2))
        else:
            for tool in tools:
                print(f"  {tool.name} ({tool.source.value}) - {tool.description}")
    
    elif args.registry_command == 'stats':
        stats = registry.get_stats()
        if args.json:
            print(json.dumps(stats, indent=2))
        else:
            print(f"Total tools: {stats['total_tools']}")
            print(f"By source: {stats['by_source']}")
            print(f"By capability: {stats['by_capability']}")
    
    elif args.registry_command == 'export':
        schema = registry.export_schema()
        print(json.dumps(schema, indent=2))


async def run_memory(args, automation: KiloSwarmAutomation) -> None:
    """Run memory command."""
    memory = automation.memory
    
    if args.memory_command == 'stats':
        stats = memory.get_stats()
        if args.json:
            print(json.dumps(stats, indent=2))
        else:
            print(f"Session: {stats['session_id']}")
            print(f"Total entries: {stats['total_entries']}")
            print(f"By type: {stats['by_type']}")
            print(f"Executions: {stats['executions']} ({stats['successful_executions']} successful)")
            print(f"Patterns learned: {stats['patterns_learned']}")
            print(f"Skills tracked: {stats['skills_tracked']}")
    
    elif args.memory_command == 'recall':
        results = memory.recall(args.goal, limit=10)
        if args.json:
            print(json.dumps(results, indent=2, default=str))
        else:
            for r in results:
                status = "✓" if r["success"] else "✗"
                print(f"  {status} {r['goal'][:70]} (similarity: {r.get('similarity_score', 0):.2f})")
    
    elif args.memory_command == 'patterns':
        patterns = memory.get_patterns("general")
        if args.json:
            print(json.dumps([p.__dict__ for p in patterns], indent=2, default=str))
        else:
            for p in patterns:
                print(f"  [{p.pattern_type}] {p.description}")
                print(f"    Confidence: {p.confidence:.2f}, Used: {p.usage_count}x")
    
    elif args.memory_command == 'skills':
        if args.tool:
            eff = memory.get_skill_effectiveness(args.tool)
            if eff:
                if args.json:
                    print(json.dumps(eff, indent=2))
                else:
                    print(f"Tool: {eff['tool']}")
                    print(f"  Calls: {eff['total_calls']} (Success: {eff['successful_calls']})")
                    print(f"  Success rate: {eff['success_rate']:.1%}")
            else:
                print(f"No data for tool: {args.tool}")
        else:
            skills = memory.get_all_skill_effectiveness()
            if args.json:
                print(json.dumps(skills, indent=2))
            else:
                for s in skills:
                    print(f"  {s['tool']}: {s['success_rate']:.1%} ({s['total_calls']} calls)")


async def run_budget(args, automation: KiloSwarmAutomation) -> None:
    """Run budget command."""
    budget = automation.budget
    
    if args.budget_command == 'status':
        status = budget.get_status()
        if args.json:
            print(json.dumps(status, indent=2))
        else:
            print("Budget Status:")
            for bt, info in status.get("global", {}).items():
                bar = "#" * int(info["utilization"] * 20) + "-" * (20 - int(info["utilization"] * 20))
                print(f"  {bt}: {bar} {info['utilization']:.1%}")
    
    elif args.budget_command == 'set-limit':
        from automation_core.budget import BudgetType
        try:
            bt = BudgetType(args.type)
        except ValueError:
            print(f"Invalid budget type: {args.type}")
            return
        
        budget.set_limit(bt, args.limit)
        print(f"Set {bt.value} limit to {args.limit}")


async def run_observability(args, automation: KiloSwarmAutomation) -> None:
    """Run observability command."""
    obs = automation.observability
    
    if args.obs_command == 'metrics':
        metrics = obs.get_metrics()
        if args.json:
            print(json.dumps(metrics, indent=2))
        else:
            for key, metric in metrics.items():
                print(f"  {key}: {metric}")
    
    elif args.obs_command == 'traces':
        traces = obs.get_all_traces()
        if args.json:
            print(json.dumps([t.to_dict() for t in traces], indent=2))
        else:
            for trace in traces[-10:]:
                d = trace.to_dict()
                print(f"  {d['trace_id']}: {len(d['spans'])} spans, {d['duration_ms']:.0f}ms")
    
    elif args.obs_command == 'dashboard':
        data = obs.get_dashboard_data()
        if args.json:
            print(json.dumps(data, indent=2))
        else:
            print(f"Active spans: {data['active_spans']}")
            print(f"Total traces: {data['total_traces']}")
            print(f"Metrics: {len(data['metrics'])}")


async def main_async() -> int:
    """Main async entry point."""
    parser = create_parser()
    args = parser.parse_args()
    
    setup_logging(args.log_level)
    
    # Load config
    config = get_config(args.config) if args.config else get_config()
    
    # Commands that don't need full automation
    if args.command in ('registry', 'config'):
        if args.command == 'registry':
            from .registry import get_registry
            registry = get_registry(config)
            if not registry._initialized:
                await registry.discover_all()
            await run_registry(args, registry)
            return 0
        elif args.command == 'config':
            await run_config(args, config)
            return 0
    
    # Create automation for other commands
    automation = KiloSwarmAutomation(config)
    
    try:
        # Initialize for commands that need it
        needs_init = args.command in ('achieve', 'plan', 'status', 'history', 'recall', 'metrics', 'mcp', 'memory', 'budget', 'observability')
        if needs_init:
            await automation.initialize()
        
        # Dispatch command
        if args.command == 'achieve':
            await run_achieve(args, automation)
        elif args.command == 'plan':
            await run_plan(args, automation)
        elif args.command == 'status':
            await run_status(args, automation)
        elif args.command == 'history':
            await run_history(args, automation)
        elif args.command == 'recall':
            await run_recall(args, automation)
        elif args.command == 'metrics':
            await run_metrics(args, automation)
        elif args.command == 'mcp':
            await run_mcp(args, automation)
        elif args.command == 'memory':
            await run_memory(args, automation)
        elif args.command == 'budget':
            await run_budget(args, automation)
        elif args.command == 'observability':
            await run_observability(args, automation)
        elif args.command == 'observability':
            await run_observability(args, automation)
        else:
            parser.print_help()
            return 1
        
        return 0
        
    except KeyboardInterrupt:
        print("\nInterrupted")
        return 130
    except Exception as e:
        logging.error(f"Command failed: {e}", exc_info=args.log_level == 'DEBUG')
        print(f"Error: {e}")
        return 1
    finally:
        await automation.shutdown()


def main() -> int:
    """Synchronous main entry point."""
    return asyncio.run(main_async())


if __name__ == "__main__":
    sys.exit(main())