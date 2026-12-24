# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a connector connection string from a structured connection object.

UI-managed connections are stored as a JSON ``connection`` object on the
catalog DB node or in Vault. The connectors still consume a connection string,
so this module converts the structured form into the URL the connectors expect.
"""

from __future__ import annotations

import base64
import ipaddress
import re
from typing import Any, Mapping
from urllib.parse import quote

DEFAULT_POSTGRES_PORT = "5432"
DEFAULT_MYSQL_PORT = "3306"
DEFAULT_ORACLE_PORT = "1521"
DEFAULT_HEAVYDB_PORT = "6274"
DEFAULT_KYUUBI_PORT = "10000"
DEFAULT_TRINO_PORT = "8080"
DEFAULT_CLICKHOUSE_PORT = "8123"
DEFAULT_PINOT_BROKER_PORT = "8099"
DEFAULT_FABRIC_PORT = "1433"
DEFAULT_HEAVYDB_PROTOCOL = "binary"


def _require(connection: Mapping[str, Any], key: str) -> str:
    value = str(connection.get(key) or "").strip()
    if not value:
        raise ValueError(f"Connection is missing required field: {key!r}")
    return value


def _enc(value: str) -> str:
    """Percent-encode a URL component, escaping reserved chars like ``/`` and ``@``."""
    return quote(value, safe="")


def _fabric_port(value: str) -> str:
    """Return a numeric TCP port, never URL or ODBC connection syntax."""
    value = value.strip()
    if not re.fullmatch(r"[0-9]{1,5}", value) or not 1 <= int(value) <= 65535:
        raise ValueError("Fabric port must be an integer between 1 and 65535")
    return str(int(value))


def _fabric_endpoint(connection: Mapping[str, Any]) -> tuple[str, str]:
    """Normalize pasted endpoints without letting them supply connector options."""
    host = _require(connection, "host").rstrip("/")
    if any(char in host for char in "?#@\\") or any(
        char.isspace() or ord(char) < 32 or ord(char) == 127 for char in host
    ):
        raise ValueError("Fabric host must not contain credentials or URL options")
    if host.startswith(("https://", "http://")):
        # Preserve the documented convenience of pasting a URL with a path.
        host = host.split("://", 1)[1].split("/", 1)[0]
    host = host.removeprefix("tcp:")
    pasted_port = ""
    if "," in host:
        host, _, candidate = host.partition(",")
        pasted_port = _fabric_port(candidate)
    elif ":" in host:
        host, _, candidate = host.partition(":")
        pasted_port = _fabric_port(candidate)
    # Fabric uses DNS endpoints. Validate every label, allowing a trailing DNS
    # root dot, so neither URL delimiters nor ODBC attributes can enter the URL.
    dns_name = host.removesuffix(".")
    if len(dns_name) > 253 or not all(
        re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?", label)
        for label in dns_name.split(".")
    ):
        raise ValueError("Fabric host must be a valid DNS hostname")
    explicit = connection.get("port")
    port = "" if explicit is None else str(explicit).strip()
    return host, _fabric_port(port) if port else pasted_port or DEFAULT_FABRIC_PORT


def _encode_private_key(pem: str) -> str:
    """Return URL-safe base64 for a PEM private key.

    A PEM cannot travel through a query string as-is: its newlines and its ``+``
    and ``/`` characters get mangled, and ``parse_qs`` decodes ``+`` as a space,
    which corrupts the key silently rather than failing. Base64 sidesteps all of
    that. An already-encoded value is passed through so re-building a connection
    string is idempotent.
    """
    if "BEGIN" not in pem:
        return pem
    return base64.urlsafe_b64encode(pem.encode()).decode()


def _pinot_port(value: str) -> str:
    """Return a numeric TCP port, never URL syntax."""
    if not re.fullmatch(r"[0-9]{1,5}", value) or not 1 <= int(value) <= 65535:
        raise ValueError("Pinot port must be an integer between 1 and 65535")
    return str(int(value))


def _pinot_flag(connection: dict[str, Any], key: str) -> bool | None:
    """A Pinot on/off setting: a real bool from the form, or a string form from
    a hand-edited connection. None when unset or blank."""
    value = connection.get(key)
    if value is None or isinstance(value, bool):
        return value
    flag = str(value).strip().lower()
    if not flag:
        return None
    if flag not in ("1", "true", "yes", "on", "0", "false", "no", "off"):
        raise ValueError(f"Pinot {key} must be a boolean")
    return flag in ("1", "true", "yes", "on")


def _pinot_broker(connection: Mapping[str, Any]) -> tuple[str, str, str]:
    """Split a pasted broker endpoint into its scheme, host and port.

    Only an authority is accepted. A path, query string, fragment or userinfo
    would otherwise reach the URL ahead of the connection's own options, so
    ``broker/db?http_scheme=http&x=`` could turn an https connection with
    credentials into plain http.

    Returns:
        The scheme pasted in front of the host (``""`` if none), the host --
        an IPv6 address in brackets -- and the port pasted after it (``""`` if
        none).
    """
    host = _require(connection, "host").rstrip("/")
    scheme = ""
    if host.lower().startswith(("https://", "http://")):
        scheme, host = host.split("://", 1)
        scheme = scheme.lower()
    if any(char in host for char in "/?#@\\") or any(
        char.isspace() or ord(char) < 32 or ord(char) == 127 for char in host
    ):
        raise ValueError(
            "Pinot broker host must be a host name or address, with no path, "
            "credentials or URL options"
        )
    port = ""
    if host.startswith("["):
        address, bracket, rest = host[1:].partition("]")
        if not bracket or not re.fullmatch(r"[0-9A-Fa-f:.]+", address):
            raise ValueError("Pinot broker host has a malformed IPv6 address")
        if rest:
            if not rest.startswith(":"):
                raise ValueError("Pinot broker host has a malformed IPv6 address")
            port = _pinot_port(rest[1:])
        host = f"[{address}]"
    elif host.count(":") > 1:
        # A bare IPv6 address: its colons are not a port separator.
        if not re.fullmatch(r"[0-9A-Fa-f:.]+", host):
            raise ValueError("Pinot broker host has a malformed IPv6 address")
        host = f"[{host}]"
    else:
        # A pasted endpoint carries its port too. Appending the Port field (or
        # the default) as well would yield ``host:443:8099``, which does not
        # parse, so a port in the host is taken out and used as the fallback.
        name, sep, candidate = host.partition(":")
        if sep:
            host, port = name, _pinot_port(candidate)
        if not re.fullmatch(r"[A-Za-z0-9._-]+", host):
            raise ValueError("Pinot broker host must be a host name or address")
    return scheme, host, port


def build_connection_string(connection: Mapping[str, Any]) -> str:
    """Return a connector connection string for a structured *connection*."""
    conn_type = str(connection.get("type") or "").strip().lower()

    if conn_type in ("postgresql", "postgres"):
        host = _require(connection, "host").rstrip("/")
        user = _require(connection, "user")
        password = _require(connection, "password")
        database = _require(connection, "database")
        port = str(connection.get("port") or "").strip() or DEFAULT_POSTGRES_PORT
        return (
            f"postgresql://{_enc(user)}:{_enc(password)}@{host}:{port}/{_enc(database)}"
        )

    if conn_type == "mysql":
        host = _require(connection, "host").rstrip("/")
        user = _require(connection, "user")
        password = _require(connection, "password")
        database = _require(connection, "database")
        port = str(connection.get("port") or "").strip() or DEFAULT_MYSQL_PORT
        return f"mysql://{_enc(user)}:{_enc(password)}@{host}:{port}/{_enc(database)}"

    if conn_type == "oracle":
        host = _require(connection, "host").rstrip("/")
        user = _require(connection, "user")
        password = _require(connection, "password")
        # ``database`` holds the service name: it is what identifies the
        # connection, and what a pluggable database is addressed by.
        service_name = _require(connection, "database")
        # A port of ``0`` is a value, not a missing one, so it is not tested
        # for truth: ``or`` would swap it for the default instead of refusing.
        raw_port = connection.get("port")
        port = str("" if raw_port is None else raw_port).strip() or DEFAULT_ORACLE_PORT
        # Host and port go into the URL unencoded. A ``/``, ``?`` or ``#`` in
        # either can push the TLS options below out of the query string, and
        # the connector, seeing no ``protocol``, would connect over plain TCP.
        # The values aren't echoed: a URL pasted into the host field carries
        # its password.
        if not (port.isascii() and port.isdigit()):
            raise ValueError("Oracle port must be a number")
        if not 0 < int(port) < 65536:
            raise ValueError("Oracle port must be between 1 and 65535")
        if any(char in "/?#@" or char.isspace() for char in host):
            raise ValueError(
                "Oracle host must be a host name or IP address, "
                "with no '/', '?', '#', '@' or spaces"
            )
        # A bare IPv6 address needs brackets, or its colons run into the port.
        if ":" in host and not host.startswith("["):
            try:
                host = f"[{ipaddress.IPv6Address(host)}]"
            except ValueError:
                raise ValueError(
                    "Oracle host must be a host name or IP address"
                ) from None
        url = (
            f"oracle://{_enc(user)}:{_enc(password)}@{host}:{port}/{_enc(service_name)}"
        )

        # TLS options, validated by the connector rather than here, so a CA or
        # DN given without ``tcps`` fails the connection test instead of being
        # dropped. The CA arrives as the uploaded file's base64 bytes, which
        # keeps it with the connection rather than as a file on every pod.
        params = []
        protocol = str(connection.get("protocol") or "").strip().lower()
        if protocol:
            params.append(f"protocol={_enc(protocol)}")
        ssl_ca_file = str(connection.get("ssl_ca_file") or "").strip()
        if ssl_ca_file:
            params.append(f"ssl_ca_data={_enc(ssl_ca_file)}")
        server_dn = str(connection.get("ssl_server_cert_dn") or "").strip()
        if server_dn:
            params.append(f"ssl_server_cert_dn={_enc(server_dn)}")
        if params:
            url += f"?{'&'.join(params)}"
        return url

    if conn_type == "snowflake":
        account = _require(connection, "account")
        warehouse = _require(connection, "warehouse")
        user = _require(connection, "user")
        database = _require(connection, "database")
        params = f"warehouse={_enc(warehouse)}&database={_enc(database)}"

        # Snowflake accounts that enforce MFA reject passwords for PERSON users and
        # forbid them on SERVICE users, so a key pair is the only credential an
        # unattended service can use. Password auth stays supported for accounts
        # that still permit it.
        private_key = str(connection.get("private_key") or "").strip()
        if private_key:
            params += f"&private_key={_enc(_encode_private_key(private_key))}"
            passphrase = str(connection.get("private_key_passphrase") or "").strip()
            if passphrase:
                params += f"&private_key_passphrase={_enc(passphrase)}"
            return f"snowflake://{_enc(user)}@{account}?{params}"

        password = _require(connection, "password")
        return f"snowflake://{_enc(user)}:{_enc(password)}@{account}?{params}"

    if conn_type == "databricks":
        host = _require(connection, "host").rstrip("/")
        if host.startswith(("https://", "http://")):
            host = host.split("://", 1)[1]
        http_path = _require(connection, "http_path")
        # ``access_token_override`` carries a Databricks token exchanged from the
        # caller's SSO identity, so the query runs with that user's privileges
        # instead of the connection's stored PAT.
        access_token = str(connection.get("access_token_override") or "").strip()
        federated = bool(access_token)
        if not access_token:
            access_token = _require(connection, "password")
        catalog = _require(connection, "database")
        url = (
            f"databricks://token:{_enc(access_token)}@{host}/{_enc(catalog)}"
            f"?http_path={_enc(http_path)}"
        )
        # The token itself is opaque, so record which credential it is. The
        # connector logs this alongside every statement it runs.
        if federated:
            url += "&auth=sso"
        return url

    if conn_type == "kyuubi":
        host = _require(connection, "host").rstrip("/")
        if host.startswith(("https://", "http://")):
            host = host.split("://", 1)[1]
        user = _require(connection, "user")
        password = _require(connection, "password")
        catalog = _require(connection, "database")
        port = str(connection.get("port") or "").strip() or DEFAULT_KYUUBI_PORT

        # An SSA client mints a fresh token per hour, so the connector needs the
        # token endpoint alongside the credentials. Without ``ssa_url`` the
        # password is treated as a JWT that nothing can refresh.
        ssa_url = str(connection.get("ssa_url") or "").strip().rstrip("/")
        params = [f"auth={'ssa' if ssa_url else 'token'}"]
        if ssa_url:
            params.append(f"ssa_url={_enc(ssa_url)}")

        # NVIDIA ships its internal CAs as a Java truststore; the connector
        # converts it to PEM since Python's ssl module cannot read a JKS. The
        # keystore can arrive either as base64 bytes uploaded through the UI --
        # which keeps it with the connection instead of requiring a file to
        # exist on every pod -- or as a path, for env-var connection strings.
        truststore_file = str(connection.get("truststore_file") or "").strip()
        truststore = str(connection.get("truststore") or "").strip()
        if truststore_file:
            params.append(f"truststore_data={_enc(truststore_file)}")
        elif truststore:
            params.append(f"truststore={_enc(truststore)}")
        if truststore_file or truststore:
            truststore_password = str(
                connection.get("truststore_password") or ""
            ).strip()
            if truststore_password:
                params.append(f"truststore_password={_enc(truststore_password)}")

        return (
            f"kyuubi://{_enc(user)}:{_enc(password)}@{host}:{port}/{_enc(catalog)}"
            f"?{'&'.join(params)}"
        )

    if conn_type == "trino":
        host = _require(connection, "host").rstrip("/")
        if host.startswith(("https://", "http://")):
            host = host.split("://", 1)[1]
        user = _require(connection, "user")
        catalog = _require(connection, "database")
        port = str(connection.get("port") or "").strip() or DEFAULT_TRINO_PORT

        # The password is optional: an unauthenticated cluster -- the usual shape
        # for a development Trino -- takes the username as a plain identity label
        # and rejects any credential, so an empty password must produce a URL with
        # no password rather than an empty one.
        password = str(connection.get("password") or "").strip()
        credentials = f"{_enc(user)}:{_enc(password)}" if password else _enc(user)

        params = []
        schema = str(connection.get("schema") or "").strip()
        if schema:
            params.append(f"schema={_enc(schema)}")
        # Left to the connector when unset: it picks https for a password or a
        # TLS port, http otherwise. See ``auto_ontology.connectors.trino``.
        http_scheme = str(connection.get("http_scheme") or "").strip().lower()
        if http_scheme:
            params.append(f"http_scheme={_enc(http_scheme)}")

        url = f"trino://{credentials}@{host}:{port}/{_enc(catalog)}"
        if params:
            url += f"?{'&'.join(params)}"
        return url

    if conn_type == "pinot":
        # The host is the broker, which runs queries. A pasted scheme is kept as
        # the transport, since the broker port alone rarely implies TLS.
        scheme_from_host, host, port_from_host = _pinot_broker(connection)
        # Optional, as in the URL: a cluster without logical databases keeps
        # every table in "default".
        database = str(connection.get("database") or "").strip() or "default"
        explicit_port = str(connection.get("port") or "").strip()
        # A pasted URL without a port means its scheme's port, as it does for
        # the controller: that is how a broker behind an ingress is addressed.
        scheme_port = {"https": "443", "http": "80"}.get(scheme_from_host)
        port = (
            _pinot_port(explicit_port)
            if explicit_port
            else port_from_host or scheme_port or DEFAULT_PINOT_BROKER_PORT
        )

        # Both credentials are optional: an open cluster takes none. A password
        # with no user is a bearer token -- the shape of a managed Pinot API key
        # -- and travels as ``token=`` rather than as basic auth.
        # The password is sent as entered: a credential can legitimately begin
        # or end with whitespace, and only a blank one means "none".
        user = str(connection.get("user") or "").strip()
        password = str(connection.get("password") or "")
        if not password.strip():
            password = ""
        credentials = ""
        params = []
        if user and password:
            credentials = f"{_enc(user)}:{_enc(password)}@"
        elif user:
            credentials = f"{_enc(user)}@"
        elif password:
            params.append(f"token={_enc(password)}")

        # Metadata comes from the controller, which defaults to the broker's
        # host on port 9000 in the connector when unset.
        controller = str(connection.get("controller") or "").strip().rstrip("/")
        if controller:
            # The connector refuses this too; checking here gives the form a
            # plain message before any other setting is looked at.
            authority = controller.split("://", 1)[-1].split("/", 1)[0]
            if "@" in authority:
                raise ValueError(
                    "Pinot controller URL must not contain credentials; "
                    "use the password or token field"
                )
            params.append(f"controller={_enc(controller)}")
        explicit_scheme = str(connection.get("http_scheme") or "").strip().lower()
        if explicit_scheme and scheme_from_host and explicit_scheme != scheme_from_host:
            # Either answer could be the mistake, and picking http would send
            # credentials in cleartext to a broker pasted as https.
            raise ValueError(
                f"Pinot broker address uses {scheme_from_host}:// but Protocol "
                f"is {explicit_scheme}; make them match or leave Protocol empty"
            )
        if scheme_from_host == "http" and not explicit_scheme and (user or password):
            # Credentials otherwise imply https; a pasted http:// alone is too
            # easy to carry over from a browser tab to count as consent.
            raise ValueError(
                "Pinot broker address uses http:// with credentials; set "
                "Protocol to http to send them in cleartext, or use https://"
            )
        http_scheme = explicit_scheme or scheme_from_host
        if http_scheme:
            params.append(f"http_scheme={_enc(http_scheme)}")
        # Both default to on in the connector, so only "off" is written.
        for flag in ("multistage", "verify_ssl"):
            if _pinot_flag(connection, flag) is False:
                params.append(f"{flag}=false")

        url = f"pinot://{credentials}{host}:{port}/{_enc(database)}"
        if params:
            url += f"?{'&'.join(params)}"
        return url

    if conn_type == "clickhouse":
        host = _require(connection, "host").rstrip("/")
        # A pasted ClickHouse Cloud endpoint carries its scheme; keep it as the
        # transport rather than dropping it, since 8443 is the only hint the
        # connector would otherwise have that the endpoint is TLS.
        scheme_from_host = ""
        if host.startswith(("https://", "http://")):
            scheme_from_host, host = host.split("://", 1)

        # A pasted endpoint carries its port as well as its scheme, and the Port
        # field is optional, so the two have to be reconciled here. Appending
        # both yields ``host:8443:8123``, which is not a "wrong port" but an
        # unparseable URL -- ``urlparse(...).port`` raises rather than returning
        # anything the connector could fall back from.
        port_from_host = ""
        if host.count(":") == 1:
            host, _, candidate = host.partition(":")
            if candidate.isdigit():
                port_from_host = candidate
            else:
                # Not a port after all; put it back rather than losing it.
                host = f"{host}:{candidate}"

        database = _require(connection, "database")
        port = (
            str(connection.get("port") or "").strip()
            or port_from_host
            or DEFAULT_CLICKHOUSE_PORT
        )

        # Both credentials are optional: a stock server runs as ``default`` with
        # an empty password. A password without a user is still sent, as
        # ``:password@`` -- the connector reads that as the default user (see
        # ``ClickHouseDatabase._ensure_client``), and dropping it instead would
        # silently downgrade the connection to unauthenticated and surface as an
        # auth failure the form gives no way to explain.
        user = str(connection.get("user") or "").strip()
        password = str(connection.get("password") or "").strip()
        credentials = ""
        if password:
            credentials = f"{_enc(user)}:{_enc(password)}@"
        elif user:
            credentials = f"{_enc(user)}@"

        params = []
        http_scheme = (
            str(connection.get("http_scheme") or "").strip().lower() or scheme_from_host
        )
        if http_scheme:
            params.append(f"http_scheme={_enc(http_scheme)}")

        url = f"clickhouse://{credentials}{host}:{port}/{_enc(database)}"
        if params:
            url += f"?{'&'.join(params)}"
        return url

    if conn_type == "fabric":
        # The portal's "SQL connection string" is a bare host, but a pasted
        # ``tcp:host,1433`` or a full URL -- scheme, path, and port all
        # included -- is common enough to accept.
        host, port = _fabric_endpoint(connection)
        client_id = _require(connection, "user")
        secret = _require(connection, "password")
        database = _require(connection, "database")
        params = []
        tenant_id = str(connection.get("tenant_id") or "").strip()
        # A real bool from the form; string forms from a hand-edited connection.
        token_auth = connection.get("token_auth")
        if token_auth is None:
            token_auth = True
        if not isinstance(token_auth, bool):
            if not isinstance(token_auth, str):
                raise ValueError("Fabric token_auth must be a boolean")
            flag = token_auth.strip().lower()
            if flag not in ("1", "true", "yes", "0", "false", "no"):
                raise ValueError("Fabric token_auth must be a boolean")
            token_auth = flag in ("1", "true", "yes")
        if token_auth:
            if not tenant_id:
                raise ValueError("Connection is missing required field: 'tenant_id'")
            params.append("auth=token")
        else:
            params.append("auth=service_principal")
        include_query_history = connection.get("include_query_history")
        if str(include_query_history).strip().lower() in ("1", "true", "yes"):
            params.append("include_query_history=true")
        if tenant_id:
            params.append(f"tenant_id={_enc(tenant_id)}")

        url = (
            f"fabric://{_enc(client_id)}:{_enc(secret)}@{host}:{port}/{_enc(database)}"
        )
        if params:
            url += f"?{'&'.join(params)}"
        return url

    if conn_type == "heavydb":
        host = _require(connection, "host").rstrip("/")
        user = _require(connection, "user")
        password = _require(connection, "password")
        database = _require(connection, "database")
        port = str(connection.get("port") or "").strip() or DEFAULT_HEAVYDB_PORT
        protocol = (
            str(connection.get("protocol") or "").strip() or DEFAULT_HEAVYDB_PROTOCOL
        )
        return (
            f"heavydb://{_enc(user)}:{_enc(password)}@{host}:{port}/{_enc(database)}"
            f"?protocol={_enc(protocol)}"
        )

    if conn_type == "bigquery":
        database = _require(connection, "database")
        # Legacy UI payloads used `database` as both the billing project and
        # connection identity. A separate project allows several named
        # connections (URL paths) to share one billing project.
        project = str(connection.get("project") or "").strip()
        metadata_database = database if project else ""
        project = project or database
        params = []
        auth_mode = (
            str(connection.get("auth_mode") or "service_account").strip().lower()
        )
        if auth_mode == "service_account":
            key = _require(connection, "credentials_json")
            if not key.startswith("{"):
                raise ValueError("BigQuery credentials_json must be a JSON key")
            params.append(
                f"credentials={_enc(base64.urlsafe_b64encode(key.encode()).decode())}"
            )
        elif auth_mode != "adc":
            raise ValueError("Unsupported BigQuery auth mode")

        datasets = connection.get("datasets") or []
        if isinstance(datasets, str):
            datasets = datasets.replace(",", "\n").splitlines()
        for dataset in datasets:
            value = str(dataset).strip()
            if value:
                params.append(f"dataset={_enc(value)}")

        location = str(connection.get("location") or "").strip()
        if location:
            params.append(f"location={_enc(location)}")
        schema = str(connection.get("schema") or "").strip()
        if schema:
            params.append(f"schema={_enc(schema)}")
        url = f"bigquery://{_enc(project)}"
        if metadata_database:
            url += f"/{_enc(metadata_database)}"
        if params:
            url += f"?{'&'.join(params)}"
        return url

    if conn_type == "odbc":
        # A DSN, or a driver name plus driver-specific attributes. Everything in
        # ``attributes`` (Server, Port, Database, ...) goes to the ODBC driver
        # verbatim; the password is only ever carried in the URL's userinfo.
        dsn = str(connection.get("dsn") or "").strip()
        filedsn = str(connection.get("filedsn") or "").strip()
        driver = str(connection.get("driver") or "").strip()
        if sum(1 for value in (dsn, filedsn, driver) if value) != 1:
            raise ValueError(
                "ODBC connection needs exactly one of 'dsn', 'filedsn' or 'driver'"
            )
        if dsn:
            params = [f"dsn={_enc(dsn)}"]
        elif filedsn:
            params = [f"filedsn={_enc(filedsn)}"]
        else:
            params = [f"driver={_enc(driver)}"]
        attributes = connection.get("attributes") or {}
        if isinstance(attributes, str):
            # The form's textarea: one KEY=VALUE per line, blank lines ignored.
            pairs = []
            for line in attributes.splitlines():
                if line.strip():
                    name, separator, value = line.partition("=")
                    if not separator or not name.strip():
                        raise ValueError(
                            f"ODBC attribute {line.strip()!r} is not KEY=VALUE"
                        )
                    pairs.append((name.strip(), value.strip()))
        elif isinstance(attributes, Mapping):
            pairs = [(str(name), str(value)) for name, value in attributes.items()]
        else:
            raise ValueError("ODBC 'attributes' must be KEY=VALUE lines or an object")
        # Imported here: the odbc module is only needed for ODBC connections.
        from auto_ontology.connectors.odbc import (
            FORM_OWNED_PARAMS,
            validate_attribute_name,
        )

        for name, value in pairs:
            if name.lower() in ("pwd", "password"):
                raise ValueError(
                    "Set the ODBC password in 'password', not 'attributes'"
                )
            if name.lower() in ("uid", "user"):
                # A second UID= would compete with the user field's, and the
                # driver picks one: maybe not the user the form shows.
                raise ValueError("Set the ODBC user in 'user', not 'attributes'")
            if name.lower() in FORM_OWNED_PARAMS:
                raise ValueError(
                    f"Set the ODBC {name!r} in its own field, not 'attributes'"
                )
            validate_attribute_name(name)
            params.append(f"{_enc(name)}={_enc(value)}")
        # The connection's identity is its ``database``; the connector reports it
        # as its database name so SQL routes to the right connection.
        database = str(connection.get("database") or "").strip()
        if database:
            params.append(f"metadata_database={_enc(database)}")
        catalog = str(connection.get("catalog") or "").strip()
        if catalog:
            params.append(f"catalog={_enc(catalog)}")
        dialect = str(connection.get("dialect") or "").strip()
        if dialect:
            params.append(f"dialect={_enc(dialect)}")
        user = str(connection.get("user") or "").strip()
        password = str(connection.get("password") or "")
        # Either may be given alone: a DSN can supply the user name while the
        # form supplies only the password, which must not be dropped.
        userinfo = ""
        if user or password:
            userinfo = _enc(user) + (f":{_enc(password)}" if password else "") + "@"
        return f"odbc://{userinfo}/?{'&'.join(params)}"

    raise ValueError(f"Unsupported connection type: {conn_type!r}")
