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
DEFAULT_REDSHIFT_PORT = "5439"
DEFAULT_REDSHIFT_SSL_MODE = "require"
DEFAULT_MYSQL_PORT = "3306"
DEFAULT_MSSQL_PORT = "1433"
DEFAULT_ORACLE_PORT = "1521"
DEFAULT_HEAVYDB_PORT = "6274"
DEFAULT_KYUUBI_PORT = "10000"
DEFAULT_TRINO_PORT = "8080"
DEFAULT_CLICKHOUSE_PORT = "8123"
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


def parse_presto_endpoint(connection: Mapping[str, Any]) -> tuple[str, str, str]:
    """Parse a bare or pasted endpoint without accepting connector URL options."""
    authority = _require(connection, "host")
    scheme = ""
    if authority.lower().startswith(("https://", "http://")):
        scheme, authority = authority.split("://", 1)
        scheme = scheme.lower()

    # Only an authority may be interpolated into the connector URL. A path,
    # query or fragment could otherwise inject TLS options or hide our own.
    endpoint = re.fullmatch(
        r"(?P<host>\[[0-9a-fA-F:.]+\]|[\w.-]+)(?::(?P<port>[0-9]+))?",
        authority.rstrip("/"),
    )
    if endpoint is None:
        raise ValueError(
            "PrestoDB host must be an endpoint without credentials or URL options"
        )
    host = endpoint["host"]
    if host.startswith("["):
        try:
            ipaddress.IPv6Address(host[1:-1])
        except ValueError:
            raise ValueError("PrestoDB host must be a valid IPv6 address") from None

    pasted_port = endpoint["port"] or ""
    explicit = connection.get("port")
    port = "" if explicit is None else str(explicit).strip()
    for candidate in (pasted_port, port):
        if candidate and (
            not re.fullmatch(r"[0-9]{1,5}", candidate)
            or not 1 <= int(candidate) <= 65535
        ):
            raise ValueError("PrestoDB port must be an integer between 1 and 65535")
    default_port = {"https": "443", "http": "80"}.get(scheme, DEFAULT_TRINO_PORT)
    return host, port or pasted_port or default_port, scheme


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

    if conn_type == "redshift":
        host = _require(connection, "host").rstrip("/")
        user = _require(connection, "user")
        password = _require(connection, "password")
        database = _require(connection, "database")
        raw_port = connection.get("port")
        port = (
            str("" if raw_port is None else raw_port).strip() or DEFAULT_REDSHIFT_PORT
        )
        # Host and port go into the URL unencoded, as for Oracle above: a '/',
        # '?' or '#' in either could start a query string ahead of the sslmode
        # appended below, which would then be read as part of another value.
        # The values aren't echoed: a URL pasted into the host field carries
        # its password.
        if not (port.isascii() and port.isdigit()):
            raise ValueError("Redshift port must be a number")
        if not 0 < int(port) < 65536:
            raise ValueError("Redshift port must be between 1 and 65535")
        # '%' too: libpq percent-decodes the host of a URI, so "%2Ftmp" would
        # connect to a Unix socket (where sslmode does not apply) and "a%2Cb"
        # to two hosts.
        if any(char in "/?#@%" or char.isspace() for char in host):
            raise ValueError(
                "Redshift host must be a host name or IP address, "
                "with no '/', '?', '#', '@', '%' or spaces"
            )
        if ":" in host or host.startswith("["):
            # An IPv6 address, bare or in brackets: checked here, so a
            # malformed one ("[abc", "[::1]x") fails with this message instead
            # of a libpq error later.
            inner = host[1:-1] if host.startswith("[") and host.endswith("]") else host
            try:
                host = f"[{ipaddress.IPv6Address(inner)}]"
            except ValueError:
                # "cluster.example.com:5439" or "[::1]:5439": an endpoint
                # copied with its port, which has a field of its own.
                if re.fullmatch(r"(?:[^:\[\]]+|\[[^\]]*\]):[0-9]+", host):
                    raise ValueError(
                        "Redshift host must not include the port; "
                        "enter it in the Port field"
                    ) from None
                raise ValueError(
                    "Redshift host must be a host name or IP address"
                ) from None
        url = f"redshift://{_enc(user)}:{_enc(password)}@{host}:{port}/{_enc(database)}"
        # Always explicit, so the stored URL says how the server is checked.
        # verify-full checks the certificate and host name against the system
        # CA store, which holds the Amazon roots Redshift certificates chain
        # to. psycopg's binary wheel bundles its own OpenSSL, whose default
        # store is empty, so the image points it at the OS bundle with
        # SSL_CERT_FILE (see the Dockerfile). verify-ca is not offered: libpq accepts sslrootcert=system only
        # with verify-full, and a bundled CA file is more than a form field.
        ssl_mode = (
            str(connection.get("ssl_mode") or "").strip().lower()
            or DEFAULT_REDSHIFT_SSL_MODE
        )
        if ssl_mode not in ("require", "verify-full"):
            raise ValueError("Redshift SSL mode must be require or verify-full")
        url += f"?sslmode={ssl_mode}"
        if ssl_mode == "verify-full":
            url += "&sslrootcert=system"
        return url

    if conn_type == "mysql":
        host = _require(connection, "host").rstrip("/")
        user = _require(connection, "user")
        password = _require(connection, "password")
        database = _require(connection, "database")
        port = str(connection.get("port") or "").strip() or DEFAULT_MYSQL_PORT
        return f"mysql://{_enc(user)}:{_enc(password)}@{host}:{port}/{_enc(database)}"

    if conn_type in ("mssql", "sqlserver"):
        host = _require(connection, "host").rstrip("/")
        user = _require(connection, "user")
        raw_password = connection.get("password")
        if raw_password is None or str(raw_password) == "":
            raise ValueError("Connection is missing required field: 'password'")
        password = str(raw_password)
        database = _require(connection, "database")
        # A port of ``0`` is a value, not a missing one, so do not use ``or``
        # before stripping/validating: it would swap ``0`` for the default.
        raw_port = connection.get("port")
        port = str("" if raw_port is None else raw_port).strip() or DEFAULT_MSSQL_PORT
        if not (port.isascii() and port.isdigit()):
            raise ValueError("SQL Server port must be a number")
        if not 0 < int(port) < 65536:
            raise ValueError("SQL Server port must be between 1 and 65535")
        if any(
            char in "/?#@\\" or char.isspace() or ord(char) < 32 or ord(char) == 127
            for char in host
        ):
            raise ValueError(
                "SQL Server host must be a host name or IP address, "
                "with no '/', '?', '#', '@', '\\', spaces, or control characters"
            )
        if host.startswith("[") or host.endswith("]"):
            if not (host.startswith("[") and host.endswith("]")):
                raise ValueError("SQL Server host must be a host name or IP address")
            try:
                host = f"[{ipaddress.IPv6Address(host[1:-1])}]"
            except ValueError:
                raise ValueError(
                    "SQL Server host must be a host name or IP address"
                ) from None
        elif ":" in host:
            try:
                host = f"[{ipaddress.IPv6Address(host)}]"
            except ValueError:
                raise ValueError(
                    "SQL Server host must be a host name or IP address"
                ) from None
        return f"mssql://{_enc(user)}:{_enc(password)}@{host}:{port}/{_enc(database)}"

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

    if conn_type in ("trino", "presto"):
        if conn_type == "presto":
            host, port, scheme_from_host = parse_presto_endpoint(connection)
        else:
            host = _require(connection, "host").rstrip("/")
            if host.startswith(("https://", "http://")):
                host = host.split("://", 1)[1]
            port = str(connection.get("port") or "").strip() or DEFAULT_TRINO_PORT
            scheme_from_host = ""
        user = _require(connection, "user")
        catalog = _require(connection, "database")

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
        # An explicit form value wins over a pasted PrestoDB endpoint's scheme.
        # Otherwise the connector infers TLS from the password or port.
        http_scheme = (
            str(connection.get("http_scheme") or "").strip().lower() or scheme_from_host
        )
        if http_scheme:
            params.append(f"http_scheme={_enc(http_scheme)}")

        if conn_type == "presto":
            ca_bundle = str(connection.get("ssl_ca_file") or "").strip()
            if ca_bundle:
                params.append(f"ca_bundle={_enc(ca_bundle)}")

        url = f"{conn_type}://{credentials}@{host}:{port}/{_enc(catalog)}"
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

    if conn_type == "athena":
        region = _require(connection, "region")
        catalog = _require(connection, "database")
        # Required here even though the connector can fall back to the AWS
        # default credential chain: that chain is the pod's own identity, and a
        # connection saved through the API must not be able to borrow it.
        access_key_id = _require(connection, "user")
        secret_access_key = _require(connection, "password")
        params = []
        # The two server settings are read as the edit check in the connections
        # service compares them: only a missing value is left out, so a JSON
        # ``0`` is the name "0" and not the default.
        for key in ("workgroup", "output_location"):
            raw = connection.get(key)
            value = "" if raw is None else str(raw).strip()
            if value:
                params.append(f"{key}={_enc(value)}")
        # ``session_token`` accompanies a temporary key pair; without it AWS
        # rejects the other two.
        for key in ("schema", "session_token"):
            value = str(connection.get(key) or "").strip()
            if value:
                params.append(f"{key}={_enc(value)}")
        include_query_history = connection.get("include_query_history")
        if str(include_query_history).strip().lower() in ("1", "true", "yes"):
            params.append("include_query_history=true")
        url = (
            f"athena://{_enc(access_key_id)}:{_enc(secret_access_key)}"
            f"@{_enc(region)}/{_enc(catalog)}"
        )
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
