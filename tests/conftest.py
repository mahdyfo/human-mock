import threading

import pytest

from humanmock.engine import DrugBook, Simulator

BIG_STACK_BYTES = 128 * 1024 * 1024


@pytest.fixture(scope="session")
def sim():
    return Simulator()


@pytest.fixture(scope="session")
def book():
    return DrugBook.build()


@pytest.hookimpl(tryfirst=True)
def pytest_pyfunc_call(pyfuncitem):
    """Runs each test on a thread with a large stack.

    JAX traces this body by recursing deeply in Python, and differentiating through the
    solver goes deeper still. On Windows the main thread's stack is not big enough, and
    it does not raise: the interpreter dies with an access violation partway through the
    run. A thread can be given a bigger stack, which costs nothing and changes no result.
    """
    names = pyfuncitem._fixtureinfo.argnames
    arguments = {name: pyfuncitem.funcargs[name] for name in names}
    outcome: dict[str, BaseException] = {}

    def call():
        try:
            pyfuncitem.obj(**arguments)
        except BaseException as error:  # Re-raised on the main thread, so pytest reports it normally.
            outcome["error"] = error

    try:
        threading.stack_size(BIG_STACK_BYTES)
    except (ValueError, RuntimeError):  # A platform that will not take it runs as before.
        return None
    thread = threading.Thread(target=call, name=f"test:{pyfuncitem.name}")
    thread.start()
    thread.join()
    if "error" in outcome:
        raise outcome["error"]
    return True
