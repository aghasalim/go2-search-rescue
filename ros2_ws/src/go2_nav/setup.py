from glob import glob

from setuptools import setup

setup(
    name="go2_nav",
    version="0.1.0",
    packages=["go2_nav"],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/go2_nav"]),
        ("share/go2_nav", ["package.xml"]),
        ("share/go2_nav/launch", glob("launch/*.py")),
        ("share/go2_nav/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    entry_points={"console_scripts": [
        "bridge = go2_nav.bridge:main",
        "safety_guard = go2_nav.safety_guard:main",
        "vla = go2_nav.vla_node:main",
    ]},
)
