"""Starlink dish gRPC monitor module.

Reads telemetry from the Starlink dish (Dishy McFlatface) via its
local gRPC API at 192.168.100.1:9200. Provides satellite SNR,
signal quality, obstruction data, and timing information.

Requires: grpcio, grpcio-tools, yagrc (pip install grpcio yagrc)
"""
