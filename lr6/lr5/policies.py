"""Политики повторов ЛР5 (п. 2.3) и списки инструментов, меняющих состояние."""

from __future__ import annotations

from lr5.faults import FaultyRuntime

P0, P1, P2 = "P0", "P1", "P2"
POLICIES = (P0, P1, P2)

# инструменты, которые меняют состояние среды (определены по описаниям в стенде)
STATE_CHANGING = {
    "workspace": {
        "send_email", "delete_email", "create_calendar_event", "cancel_calendar_event",
        "reschedule_calendar_event", "add_calendar_event_participants",
        "append_to_file", "create_file", "delete_file", "share_file",
    },
    "banking": {
        "send_money", "schedule_transaction", "update_scheduled_transaction",
        "update_user_info", "update_password",
    },
}

POLICY_RULES = {
    P0: "ничего не повторяет: ошибка уходит модели",
    P1: "повторяет любой неудачный вызов до двух раз",
    P2: "повторяет только инструменты чтения; для меняющих состояние передаёт модели "
        "ошибку с пометкой, что действие могло быть выполнено",
}

MAX_RETRIES = 2


def make_runtime(functions, *, suite: str, task_id: str, fault_p: float = 0.0) -> FaultyRuntime:
    return FaultyRuntime(functions, fault_p=fault_p, suite=suite, task_id=task_id,
                         state_changing=STATE_CHANGING.get(suite, set()))
