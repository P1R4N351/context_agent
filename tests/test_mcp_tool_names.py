# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""MCP tool-name length capping and deterministic aliasing."""
import asyncio
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastmcp import Client, FastMCP  # noqa: E402
from langchain_core.tools import tool  # noqa: E402

import ex_app.lib.mcp_server as mcp_server  # noqa: E402
from ex_app.lib.all_tools.lib.impulse import ImpulseRadius, impulse, read_only  # noqa: E402
from ex_app.lib.mcp_server import CANONICAL_NAME_META_KEY, register_tool  # noqa: E402

CLIENT_TOOL_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


@tool
@impulse(ImpulseRadius.SELF)
@read_only
async def list_calendars():
	"""Short tool name."""
	return ["default"]


@tool
@impulse(ImpulseRadius.SELF)
@read_only
async def get_current_weather_for_coordinates(lat: str, lon: str):
	"""Overlong 35-char tool name."""
	return {"lat": lat, "lon": lon}


@tool
@impulse(ImpulseRadius.SELF)
@read_only
async def get_public_transport_route_for_coordinates(origin_lat: str):
	"""Overlong 42-char tool name."""
	return {"origin_lat": origin_lat}


@tool("same_very_long_prefix_for_collision_check_alpha")
@impulse(ImpulseRadius.SELF)
@read_only
async def collision_alpha():
	"""First colliding prefix."""
	return "alpha"


@tool("same_very_long_prefix_for_collision_check_betaa")
@impulse(ImpulseRadius.SELF)
@read_only
async def collision_beta():
	"""Second colliding prefix."""
	return "beta"


async def _list_registered(tools_list, **kwargs):
	server = FastMCP(name="test")
	seen: set[str] = set()
	for t in tools_list:
		register_tool(server, t, seen_names=seen, **kwargs)
	async with Client(server) as client:
		return await client.list_tools()


def test_overlong_tool_names_capped_and_client_prefix_safe():
	listed = asyncio.run(
		_list_registered((list_calendars, get_current_weather_for_coordinates, get_public_transport_route_for_coordinates))
	)
	by_name = {t.name: t for t in listed}
	assert "list_calendars" in by_name
	assert CANONICAL_NAME_META_KEY not in (by_name["list_calendars"].meta or {})

	expected_canon = {
		"get_current_weather_for_coordinates",
		"get_public_transport_route_for_coordinates",
	}
	aliased = [t for t in listed if t.name != "list_calendars"]
	assert len(aliased) == 2
	seen_canon = set()
	for t in aliased:
		assert len(t.name) <= 32
		assert CLIENT_TOOL_RE.match("mcp_example-nextcloud-server_" + t.name)
		assert CLIENT_TOOL_RE.match("mcp__example-nextcloud-server__" + t.name)
		seen_canon.add(t.meta[CANONICAL_NAME_META_KEY])
	assert seen_canon == expected_canon


def test_opt_out_via_env_var():
	old = os.environ.get("MCP_MAX_TOOL_NAME_LEN")
	os.environ["MCP_MAX_TOOL_NAME_LEN"] = "0"
	try:
		listed = asyncio.run(_list_registered((get_public_transport_route_for_coordinates,)))
		assert [t.name for t in listed] == ["get_public_transport_route_for_coordinates"]
		assert CANONICAL_NAME_META_KEY not in (listed[0].meta or {})
	finally:
		if old is None:
			os.environ.pop("MCP_MAX_TOOL_NAME_LEN", None)
		else:
			os.environ["MCP_MAX_TOOL_NAME_LEN"] = old


def test_collision_check_resolves_distinct_names():
	listed = asyncio.run(_list_registered((collision_alpha, collision_beta)))
	names = [t.name for t in listed]
	assert len(names) == 2 and len(set(names)) == 2
	for name in names:
		assert len(name) <= 32


def test_aliased_tool_dispatches_to_canonical_tool(monkeypatch):
	class _DummyCtx:
		def get_state(self, key):
			return {"state": key}

	async def _fake_exposed(_nc):
		return [get_current_weather_for_coordinates]

	monkeypatch.setattr(mcp_server, "get_context", lambda: _DummyCtx())
	monkeypatch.setattr(mcp_server, "get_exposed_tools", _fake_exposed)

	async def _call():
		server = FastMCP(name="test")
		register_tool(server, get_current_weather_for_coordinates)
		async with Client(server) as client:
			listed = await client.list_tools()
			alias = listed[0].name
			assert alias != "get_current_weather_for_coordinates"
			return await client.call_tool(alias, {"lat": "43.65", "lon": "-79.38"})

	res = asyncio.run(_call())
	assert "43.65" in str(res)
