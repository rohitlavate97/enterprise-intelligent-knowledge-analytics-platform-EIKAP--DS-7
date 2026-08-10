"""
Command line entry point for EIKAP Admin Utilities.
"""
import argparse
import sys
from typing import Optional

from rich.console import Console
from apps.cli.admin_cli import CLIAdmin

console = Console()


def main(args: Optional[list] = None) -> None:
    """Main entry point for CLI."""
    parser = argparse.ArgumentParser(
        prog="eikap-admin",
        description="EIKAP CLI Admin Utilities"
    )
    subparsers = parser.add_subparsers(dest="command", required=True, help="Available commands")

    # health command
    subparsers.add_parser(
        "health", 
        help="Prints platform health, CPU/Memory status, registered modules."
    )

    # modules command
    modules_parser = subparsers.add_parser(
        "modules", 
        help="Prints formatted table of modules."
    )
    modules_parser.add_argument(
        "--category", "-c", 
        type=str, 
        default=None, 
        help="Filter by category"
    )

    # compliance command
    compliance_parser = subparsers.add_parser(
        "compliance", 
        help="Run compliance check on a module."
    )
    compliance_parser.add_argument(
        "module_name", 
        type=str, 
        help="Name of the module to check"
    )

    # audit command
    audit_parser = subparsers.add_parser(
        "audit", 
        help="View restricted module audit logs."
    )
    audit_parser.add_argument(
        "--limit", "-l", 
        type=int, 
        default=20, 
        help="Number of logs to view"
    )

    # user command
    user_parser = subparsers.add_parser(
        "user", 
        help="Create a user and generate JWT token."
    )
    user_parser.add_argument(
        "username", 
        type=str, 
        help="Username of the new user"
    )
    user_parser.add_argument(
        "--role", "-r", 
        type=str, 
        default="user", 
        help="Role for the new user"
    )

    parsed_args = parser.parse_args(args)
    admin = CLIAdmin()

    try:
        if parsed_args.command == "health":
            admin.health()
        elif parsed_args.command == "modules":
            admin.modules_list(category=parsed_args.category)
        elif parsed_args.command == "compliance":
            admin.run_compliance(module_name=parsed_args.module_name)
        elif parsed_args.command == "audit":
            admin.view_audit(limit=parsed_args.limit)
        elif parsed_args.command == "user":
            admin.create_user(username=parsed_args.username, role=parsed_args.role)
    except Exception as e:
        console.print(f"[bold red]An unexpected error occurred:[/bold red] {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
