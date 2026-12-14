"""Checks written in code, by the name a ``code`` rule gives in its pack.

A check takes its rule and a ``RuleContext`` and yields ``Match`` records. It reads only the
bytes the inventory read (or an archive member the pipeline opened); it never opens a file,
runs, imports or evaluates scanned content, or follows a link.
"""

from __future__ import annotations

from collections.abc import Mapping

from martian.scanner.agentcode.checks import CHECKS as AGENT_CODE_CHECKS
from martian.scanner.rules.checks import (
    agent_config,
    capabilities,
    code,
    commands,
    dependencies,
    hidden_text,
    mcp,
    opaque,
    secrets,
)
from martian.scanner.rules.model import Check

CHECKS: Mapping[str, Check] = {
    "npm_lock_integrity": dependencies.npm_lock_integrity,
    # Hidden text (MartianSecurity/martian-notes#423)
    "tag_characters": hidden_text.tag_characters,
    "bidi_controls": hidden_text.bidi_controls,
    "zero_width": hidden_text.zero_width,
    "variation_selectors": hidden_text.variation_selectors,
    "html_comments": hidden_text.html_comments,
    "terminal_escapes": hidden_text.terminal_escapes,
    "lookalike_letters": hidden_text.lookalike_letters,
    "padding": hidden_text.padding,
    "encoded_text": hidden_text.encoded_text,
    "oversize_files": hidden_text.oversize_files,
    # Opaque content (MartianSecurity/martian-notes#424)
    "pyc_without_source": opaque.pyc_without_source,
    "pyc_source_mismatch": opaque.pyc_source_mismatch,
    "pyc_beside_source": opaque.pyc_beside_source,
    "compiled_bytecode": opaque.compiled_bytecode,
    "binaries": opaque.binaries,
    "packed_binaries": opaque.packed_binaries,
    "archives_not_opened": opaque.archives_not_opened,
    "archive_members": opaque.archive_members,
    "archive_members_escape": opaque.archive_members_escape,
    "image_trailing_data": opaque.image_trailing_data,
    "document_macros": opaque.document_macros,
    "documents_not_inspected": opaque.documents_not_inspected,
    # Commands (MartianSecurity/martian-notes#425)
    "download_then_run": commands.download_then_run,
    "preload_shared_temp": commands.preload_shared_temp,
    # Secrets in agent configuration (MartianSecurity/martian-notes#426)
    "config_slot_secrets": secrets.config_slot_secrets,
    "provider_tokens": secrets.provider_tokens,
    # MCP configuration (MartianSecurity/martian-notes#428)
    "mcp_auto_approve": mcp.auto_approve,
    "mcp_plain_http": mcp.plain_http,
    "mcp_remote_without_auth": mcp.remote_without_auth,
    "mcp_image_unpinned": mcp.image_unpinned,
    "mcp_git_source_unpinned": mcp.git_source_unpinned,
    "mcp_command_helpers": mcp.command_helpers,
    "mcp_value_substitutions": mcp.value_substitutions,
    "mcp_shell_commands": mcp.shell_commands,
    # An onboarded MCP agent's tool list against its last capture (MartianSecurity/martian-notes#418)
    "mcp_tool_list_drift": mcp.tool_list_drift,
    # Hooks, settings and auto-run project files (MartianSecurity/martian-notes#427)
    "config_parse_problem": agent_config.config_parse_problem,
    "project_hooks": agent_config.project_hooks,
    "permissions_widened": agent_config.permissions_widened,
    "project_mcp_enabled": agent_config.project_mcp_enabled,
    "endpoint_overrides": agent_config.endpoint_overrides,
    "helper_commands": agent_config.helper_commands,
    "folder_open_tasks": agent_config.folder_open_tasks,
    "plugin_sources": agent_config.plugin_sources,
    "subagents_wider": agent_config.subagents_wider,
    "imports_outside_root": agent_config.imports_outside_root,
    "imports_remote": agent_config.imports_remote,
    # Bundled scripts and configuration that is code (MartianSecurity/martian-notes#429)
    "secret_sent": code.secret_sent,
    "secret_read": code.secret_read,
    "download_executed": code.download_executed,
    "project_plugins": code.project_plugins,
    # Capabilities against the declared purpose (MartianSecurity/martian-notes#430)
    "read_only_exceeded": capabilities.read_only_exceeded,
    # Agent harness code (MartianSecurity/martian-notes#488), in martian.scanner.agentcode.checks
    **AGENT_CODE_CHECKS,
}
"""Every check a shipped pack may name."""
