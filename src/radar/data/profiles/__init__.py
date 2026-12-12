"""Profiles: the 10.67M pool, its Qwen-tokenized cache, and the Privasis-Zero benchmark.

``source`` reads the pool's parquet and decides its split, ``address_parts``
cuts a row's address into the parts a placeholder asks for, ``pool`` draws rows
for the builds that pair them with documents, ``pool_cache`` builds and audits
the tokenized cache, ``synthesis`` (with ``anglophone`` and ``fakers``)
fabricates the values a sample is rendered from, ``serialization`` renders a
profile as text, and ``evaluation`` is the Privasis-Zero benchmark.
"""
