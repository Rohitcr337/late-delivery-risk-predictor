"""Human-readable labels for Brazilian state codes (plain ASCII)."""

STATE_NAMES: dict[str, str] = {
    "AC": "Acre",
    "AL": "Alagoas",
    "AP": "Amapa",
    "AM": "Amazonas",
    "BA": "Bahia",
    "CE": "Ceara",
    "DF": "Distrito Federal",
    "ES": "Espirito Santo",
    "GO": "Goias",
    "MA": "Maranhao",
    "MT": "Mato Grosso",
    "MS": "Mato Grosso do Sul",
    "MG": "Minas Gerais",
    "PA": "Para",
    "PB": "Paraiba",
    "PR": "Parana",
    "PE": "Pernambuco",
    "PI": "Piaui",
    "RJ": "Rio de Janeiro",
    "RN": "Rio Grande do Norte",
    "RS": "Rio Grande do Sul",
    "RO": "Rondonia",
    "RR": "Roraima",
    "SC": "Santa Catarina",
    "SP": "Sao Paulo",
    "SE": "Sergipe",
    "TO": "Tocantins",
}


def state_label(code: str) -> str:
    """Return ``"Bahia (BA)"`` for a known code, else the code itself."""
    key = str(code).strip().upper()
    name = STATE_NAMES.get(key)
    if name is None:
        return str(code)
    return f"{name} ({key})"


def state_options(codes: list[str]) -> list[str]:
    """Return state codes sorted by their full display name."""
    return sorted((str(c) for c in codes), key=lambda c: (STATE_NAMES.get(str(c).strip().upper(), str(c)).lower(), str(c)))
