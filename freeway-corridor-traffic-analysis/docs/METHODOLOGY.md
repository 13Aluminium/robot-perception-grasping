# Methodology

Delay is estimated as:

`delay = flow x length x max(0, 1/speed - 1/threshold)`

where `flow` is hourly volume, `length` is corridor segment length, `speed` is observed speed, and `threshold` is a free-flow or policy threshold speed.
