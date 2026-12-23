#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Saf AST-tabanlı deterministik Türkçe aritmetik ve yüzde hesaplayıcı.

Yalnızca açık dört işlem (`+`, `-`, `*`, `/`, parantez) veya Türkçe yüzde
ifadelerini (`120 sayısının yüzde 25'i`, `120'nin %25'i`) değerlendirir.
`eval()` ASLA kullanılmaz. Kanun/madde numaraları, etik ikilemler veya
serbest metin içeren sorgularda deterministik olarak `None` döner.
"""

from __future__ import annotations

import ast
import operator
import re
from typing import Any, Dict, Optional

_MAX_ABS_OPERAND = 1e12
_MAX_EXPONENT = 12
_MAX_AST_NODES = 32

_TR_LOWER_MAP = str.maketrans("IİÇĞÖŞÜ", "ıiçğöşü")

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}

_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_ONLY_NUMBER_RE = re.compile(
    r"(?:sadece|yalnızca|yalnizca)\s+(?:sayıyı|sayiyi|sonucu|rakamı|rakami)\s*(?:yaz|ver|söyle|soyle)?",
    re.IGNORECASE,
)

# Temizlenecek soru/yönerge ekleri (yalnız başta/sonda)
_TRAILING_FILLER_RE = re.compile(
    r"(?:\b(?:kaçtır|kactir|kaç\s+eder|kac\s+eder|kaç\s+yapar|kac\s+yapar|"
    r"kaç\s+olur|kac\s+olur|kaç|kac|sonucu\s+nedir|sonucu\s+kaçtır|sonucu\s+kactir|"
    r"değeri\s+nedir|degeri\s+nedir|nedir|hesapla|bul|söyle|soyle|yaz|lütfen|lutfen|"
    r"eşittir|esittir|eder|yapar)\b|[?.!:=,])+\s*$",
    re.IGNORECASE,
)

_LEADING_FILLER_RE = re.compile(
    r"^\s*(?:lütfen|lutfen|hesapla|şunu\s+hesapla|sunu\s+hesapla|"
    r"bana\s+söyle|bana\s+soyle|sonuç|sonuc)\s*[:,\s]+",
    re.IGNORECASE,
)

# Türkçe yüzde kalıpları:
#   "120 sayısının yüzde 25'i"
#   "120'nin yüzde 25'i"
#   "120'nin %25'i"
#   "yüzde 25'i 120"
#   "%25'i 120"
_PCT_BASE_FIRST_RE = re.compile(
    r"^\s*(-?\d+(?:[.,]\d+)?)\s*"
    r"(?:sayısının|sayisinin|rakamının|rakaminin|'?(?:nin|nın|nun|nün|in|ın|un|ün)|’?(?:nin|nın|nun|nün|in|ın|un|ün))?\s*"
    r"(?:yüzde|yuzde|%)\s*(-?\d+(?:[.,]\d+)?)\s*(?:'?[ıiuü]?’?|’?[ıiuü]?)?\s*$",
    re.IGNORECASE,
)

_PCT_RATE_FIRST_RE = re.compile(
    r"^\s*(?:yüzde|yuzde|%)\s*(-?\d+(?:[.,]\d+)?)\s*(?:'?[ıiuü]|’?[ıiuü])?\s*"
    r"(-?\d+(?:[.,]\d+)?)\s*$",
    re.IGNORECASE,
)

_PURE_EXPR_RE = re.compile(r"^[0-9+\-*/().\s]+$")
_NUM_TOKEN_RE = re.compile(r"\d+(?:\.\d+)?")
_BIN_OP_TOKEN_RE = re.compile(r"(?<=\d)\s*[+\-*/]\s*(?=[\d(+\-])|(?<=\))\s*[+\-*/]\s*(?=[\d(+\-])")


def _tr_lower(text: str) -> str:
    return (text or "").translate(_TR_LOWER_MAP).lower()


def _format_number(val: float) -> str:
    if abs(val - round(val)) < 1e-9:
        return str(int(round(val)))
    return f"{val:.6f}".rstrip("0").rstrip(".")


def _safe_eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        fval = float(node.value)
        if abs(fval) > _MAX_ABS_OPERAND:
            raise ValueError("Operand sınırı aşıldı")
        return fval
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return float(_UNARY_OPS[type(node.op)](_safe_eval_node(node.operand)))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _safe_eval_node(node.left)
        right = _safe_eval_node(node.right)
        if isinstance(node.op, ast.Div) and abs(right) < 1e-15:
            raise ZeroDivisionError("Sıfıra bölme")
        if isinstance(node.op, ast.Pow):
            if abs(right) > _MAX_EXPONENT:
                raise ValueError("Üs sınırı aşıldı")
        res = float(_BIN_OPS[type(node.op)](left, right))
        if abs(res) > _MAX_ABS_OPERAND * 100:
            raise ValueError("Sonuç sınırı aşıldı")
        return res
    raise ValueError(f"İzin verilmeyen AST düğümü: {type(node).__name__}")


def _safe_eval_expr(expr: str) -> float:
    tree = ast.parse(expr, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > _MAX_AST_NODES:
        raise ValueError("İfade çok karmaşık")
    return _safe_eval_node(tree)


def _strip_query_wrappers(query: str) -> tuple[str, bool]:
    only_number = bool(_ONLY_NUMBER_RE.search(query or ""))
    s = _tr_lower(query or "")
    s = _ONLY_NUMBER_RE.sub(" ", s)
    s = s.replace("’", "'").replace("`", "'").replace("´", "'")
    s = s.replace("?", " ").replace("=", " ")
    s = " ".join(s.split())
    s = _LEADING_FILLER_RE.sub("", s).strip()
    prev = None
    while prev != s:
        prev = s
        s = _TRAILING_FILLER_RE.sub("", s).strip()
    return s, only_number


def _to_float_str(raw: str) -> str:
    return raw.replace(",", ".")


def try_solve_arithmetic(query: str) -> Optional[Dict[str, Any]]:
    """Saf Türkçe aritmetik veya yüzde sorusunu AST-güvenli biçimde çözer; uymazsa `None` döner."""
    if not query or len(query) > 160:
        return None

    cleaned, only_number = _strip_query_wrappers(query)
    if not cleaned:
        return None

    # Kalıp A: Yüzde hesabı
    m_base = _PCT_BASE_FIRST_RE.match(cleaned)
    if m_base:
        base_s = _to_float_str(m_base.group(1))
        rate_s = _to_float_str(m_base.group(2))
        expr = f"({base_s} * {rate_s}) / 100"
        try:
            val = _safe_eval_expr(expr)
        except Exception:
            return None
        formatted = _format_number(val)
        resp = formatted if only_number else f"{_format_number(float(base_s))} sayısının %{ _format_number(float(rate_s)) }'i = {formatted}"
        return {
            "tool": "arithmetic",
            "expression": expr,
            "result": formatted,
            "only_number": only_number,
            "response_text": resp,
        }

    m_rate = _PCT_RATE_FIRST_RE.match(cleaned)
    if m_rate:
        rate_s = _to_float_str(m_rate.group(1))
        base_s = _to_float_str(m_rate.group(2))
        expr = f"({base_s} * {rate_s}) / 100"
        try:
            val = _safe_eval_expr(expr)
        except Exception:
            return None
        formatted = _format_number(val)
        resp = formatted if only_number else f"{_format_number(float(base_s))} sayısının %{ _format_number(float(rate_s)) }'i = {formatted}"
        return {
            "tool": "arithmetic",
            "expression": expr,
            "result": formatted,
            "only_number": only_number,
            "response_text": resp,
        }

    # Kalıp B: Saf dört işlem (Türkçe kelime veya operatör sembolü)
    expr = cleaned
    # Rakamlar arası ondalık virgülü noktaya çevir
    expr = re.sub(r"(\d),(\d)", r"\1.\2", expr)
    # Türkçe/Unicode operatör dönüşümleri
    expr = expr.replace("×", " * ").replace("⋅", " * ").replace("÷", " / ").replace("−", " - ")
    expr = re.sub(r"\b(?:çarpı|carpi|kere|defa)\b", " * ", expr)
    expr = re.sub(r"\b(?:bölü|bolu)\b", " / ", expr)
    expr = re.sub(r"\b(?:artı|arti|topla)\b", " + ", expr)
    expr = re.sub(r"\b(?:eksi|çıkar|cikar)\b", " - ", expr)
    expr = re.sub(r"(?<=\d)\s*x\s*(?=\d)", " * ", expr)
    expr = " ".join(expr.split())

    # Katı saflık kapısı: sadece rakam, nokta, parantez ve +-*/ kalmalı
    if not _PURE_EXPR_RE.match(expr):
        return None
    if len(_NUM_TOKEN_RE.findall(expr)) < 2:
        return None
    if not _BIN_OP_TOKEN_RE.search(expr):
        return None

    try:
        val = _safe_eval_expr(expr)
    except Exception:
        return None

    formatted = _format_number(val)
    pretty_expr = expr.replace("*", "×").replace("/", "÷")
    resp = formatted if only_number else f"{pretty_expr} = {formatted}"
    return {
        "tool": "arithmetic",
        "expression": expr,
        "result": formatted,
        "only_number": only_number,
        "response_text": resp,
    }
