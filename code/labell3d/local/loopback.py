"""Reach only this computer when checking for a running viewer."""
from http.client import HTTPConnection
import json


def read_service_status(port, endpoint, timeout):
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError('Invalid local viewer port.')
    connection = HTTPConnection('127.0.0.1', port, timeout=timeout)
    try:
        connection.request('GET', endpoint)
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError('The local viewer did not return its status.')
        return json.load(response)
    finally:
        connection.close()
