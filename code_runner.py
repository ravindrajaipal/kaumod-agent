import re
import sys
import traceback
import io
import itertools
import ast
import builtins
from typing import Dict, Any
from apex_core.tools.base import BaseTool

class SecurityASTValidator(ast.NodeVisitor):
    """
    Defensive AST validator inspecting Python code before compilation.
    Detects and blocks AST nodes used in sandbox escape techniques.
    """
    FORBIDDEN_MODULES = {
        "os", "subprocess", "sys", "socket", "pty", "shutil", "posix",
        "nt", "ctypes", "signal", "multiprocessing", "threading",
        "importlib", "pickle", "marshal", "shelve", "webbrowser", "inspect", "builtins",
        "asyncio", "tempfile", "glob", "platform",
        "urllib", "ftplib", "http", "xmlrpc",
        "gc", "sqlite3", "dbm",
        "runpy", "zipimport", "pkgutil",
        "linecache", "traceback", "faulthandler", "pdb",
        "fcntl", "syslog", "resource", "termios",
        "mmap", "dis",
        "types", "site",
        "code", "codecs", "_thread",
        "cProfile", "profile", "timeit", "symtable", "tracemalloc",
        "py_compile", "compileall", "tarfile", "zipfile",
        "smtplib", "imaplib", "poplib", "socketserver", "ssl",
        "pwd", "grp", "spwd", "winreg", "msvcrt",
        "pip", "venv", "ensurepip", "distutils", "setuptools",
        "curses", "getpass", "crypt", "mailbox",
        "tty", "readline", "rlcompleter",
        "pydoc", "sysconfig", "doctest",
        "wsgiref", "unittest", "cmd",
        "mailcap", "cgitb", "asyncore", "asynchat",
        "uu", "wave", "aifc", "sunau",
        "netrc", "plistlib", "xdrlib",
        "fileinput", "filecmp", "tokenize",
        "gzip", "bz2", "lzma",
        "pathlib", "mimetypes",
        "concurrent", "bdb",
        "codeop", "trace",
        "posixpath", "ntpath", "genericpath",
        "fnmatch", "shlex", "getopt", "optparse",
        "logging", "configparser",
        "contextlib", "uuid", "argparse",
        "select", "selectors",
        "nntplib", "telnetlib", "nis", "ossaudiodev", "cgi",
        "zlib", "pyclbr",
        "stat", "operator", "sched",
        "posixipc", "cryptography", "secrets", "audioop", "chunk", "imghdr", "sndhdr", "pipes"
    }
    
    FORBIDDEN_CALLS = {
        "eval", "exec", "compile", "open", "getattr", "setattr",
        "delattr", "__import__", "globals", "locals", "vars", "breakpoint", "input",
        "help", "exit", "quit", "memoryview"
    }
    
    FORBIDDEN_ATTRS = {
        "__subclasses__", "__globals__", "__code__", "__bases__",
        "__mro__", "__builtins__", "__class__", "__dict__", "__closure__",
        "__reduce__", "__reduce_ex__", "__init_subclass__", "__setstate__", "__getstate__", "__wrapped__",
        "__loader__", "__spec__", "__file__",
        "__traceback__", "tb_frame", "tb_next",
        "f_back", "f_globals", "f_locals", "f_builtins", "f_code",
        "gi_frame", "cr_frame", "ag_frame", "gi_code", "cr_code", "ag_code",
        "sys", "os", "modules", "load_module",
        "co_code", "co_consts", "co_names", "co_varnames", "co_freevars", "co_cellvars",
        "co_flags", "co_stacksize",
        "co_positions", "co_lines", "co_lnotab", "co_qualname",
        "cr_await", "gi_yieldfrom", "ag_await", "f_trace",
        "__class_getitem__", "__prepare__", "co_exceptiontable",
        "f_lasti", "f_lineno", "co_firstlineno",
        "co_nlocals", "co_argcount", "co_posonlyargcount", "co_kwonlyargcount",
        "tb_lasti", "tb_lineno", "co_filename", "co_name", "__mro_entries__", "__subclasshook__", "__subclasscheck__", "__instancecheck__", "co_linetable", "__orig_bases__", "__parameters__", "__annotations__", "__weakref__", "__module__", "__package__", "__slots__", "__self__", "__func__", "__base__", "__objclass__", "__defaults__", "__kwdefaults__", "__type_params__", "__orig_class__", "__text_signature__", "__qualname__", "__match_args__", "__static_attributes__", "__notes__", "__cause__", "__context__", "__fspath__", "__delattr__", "__sizeof__", "__classcell__", "__buffer__", "__dir__", "__release_buffer__", "__set_name__", "f_trace_lines", "f_trace_opcodes", "gi_running", "cr_origin", "ag_running", "__copy__", "__deepcopy__", "__replace__", "cr_running", "__set__", "__delete__", "__cached__", "co_extra", "f_exc_traceback", "f_exc_type", "f_exc_value", "co_version", "__missing__", "__path__", "__annotate__", "f_valuestack", "co_warmup", "__all__", "f_generator", "gi_suspended", "cr_suspended", "ag_suspended", "__weakrefoffset__", "__dictoffset__", "__weaklistoffset__", "__itemsize__", "__basicsize__", "__flags__", "__vectorcalloffset__", "__abstractmethods__", "__isabstractmethod__", "__copyreg__", "__slotnames__", "__managed_dict__", "__static_type__", "f_localsplus", "__func_code__", "__func_globals__", "f_blockstack", "co_cell2arg", "__compiled__", "__loader_spec__", "__annotate_func__", "__orig_init__", "__annotations_cache__", "__type_annotations__", "__classdict__", "__static_attributes_keys__", "__signature__", "__wrapped_orig__", "__unstable_dict__", "__extra_traits__", "__dict_entry__", "__func_closure__", "__func_defaults__", "__func_dict__", "__warningregistry__", "__module_spec__", "__co_consts__", "__dataclass_fields__", "__dataclass_params__", "__pydantic_core_schema__", "__pydantic_validator__", "__pydantic_fields__", "__pydantic_fields_set__", "__pydantic_extra__", "__pydantic_private__", "__pydantic_complete__", "__pydantic_serializer__", "__pydantic_decorators__", "__pydantic_generic_metadata__", "__pydantic_parent_namespace__", "__pydantic_root_model__", "__pydantic_custom_init__", "__pydantic_post_init__", "__pydantic_init_subclass__", "__dataclass_transform__", "__dataclass_init__", "__pydantic_reset_parent_namespace__", "__pydantic_model_complete__", "__pydantic_set_model_complete__", "__dataclass_orig_bases__", "__pydantic_computed_fields__", "__pydantic_mock_validator__", "__pydantic_mock_serializer__", "__pydantic_private_attributes__", "__dataclass_repr__", "__dataclass_hash__", "__pydantic_serializer_functions__", "__pydantic_validator_functions__", "__dataclass_slots__", "__dataclass_kw_only__", "__dataclass_post_init__", "__pydantic_core_config__", "__pydantic_serializer_config__", "__pydantic_validator_config__", "__dataclass_default__", "__dataclass_type__", "__pydantic_model_config__", "__pydantic_model_name__", "__pydantic_model_fields__", "__dataclass_field_name__", "__dataclass_metadata__", "__pydantic_generic_args__", "__pydantic_generic_origin__", "__dataclass_default_factory__", "__pydantic_fields_defaults__", "__dataclass_repr_args__", "__pydantic_serializer_modes__", "__pydantic_validator_modes__", "__dataclass_field_doc__", "__pydantic_model_dump_schema__", "__pydantic_validate_schema__", "__pydantic_fields_types__", "__pydantic_core_metadata__", "__dataclass_field_type__", "__dataclass_field_default__", "__pydantic_extra_types__", "__pydantic_computed_fields_set__", "__pydantic_fields_set_type__", "__dataclass_field_name_list__", "__pydantic_extra_fields__", "__pydantic_schema_generator__", "__pydantic_serializer_functions_set__", "__pydantic_validator_functions_set__", "__dataclass_field_metadata_dict__", "__pydantic_root_validator_modes__", "__pydantic_parent_namespace_dict__", "__pydantic_custom_root_type__", "__pydantic_field_validator_keys__", "__dataclass_field_type_map__", "__pydantic_model_validator_keys__", "__pydantic_serializer_modes_set__", "__pydantic_serializer_configs_set__", "__pydantic_validator_configs_set__", "__dataclass_field_name_tuple__", "__pydantic_model_fields_types__", "__pydantic_extra_fields_dict__", "__pydantic_serializer_configs_dict__", "__pydantic_validator_configs_dict__", "__dataclass_field_types_dict__", "__pydantic_custom_init_subclass__", "__pydantic_post_init_subclass__", "__pydantic_serializer_defaults_dict__", "__pydantic_validator_defaults_dict__", "__dataclass_field_defaults_tuple__", "__pydantic_custom_root_schema__", "__pydantic_schema_cache__", "__pydantic_serializer_cache__", "__pydantic_validator_cache__", "__dataclass_field_defaults_dict__", "__pydantic_custom_root_field__", "__pydantic_core_schema_cache__", "__dataclass_field_type_list__", "__pydantic_model_fields_set__", "__pydantic_generic_metadata_dict__", "__dataclass_field_metadata_tuple__", "__pydantic_custom_root_type_dict__", "__dataclass_field_metadata_set__", "__pydantic_custom_root_type_tuple__", "__pydantic_model_fields_dict__", "__dataclass_field_type_tuple__", "__pydantic_generic_metadata_set__", "__dataclass_field_metadata_list__", "__pydantic_custom_root_type_list__", "__pydantic_model_fields_tuple__", "__dataclass_field_type_set__", "__pydantic_generic_metadata_tuple__", "__dataclass_field_metadata_map__", "__pydantic_custom_root_type_set__", "__pydantic_model_fields_set_dict__", "__dataclass_field_defaults_set__", "__pydantic_generic_metadata_map__", "__dataclass_field_metadata_keys__", "__pydantic_custom_root_type_keys__", "__pydantic_model_fields_keys__", "__dataclass_field_defaults_map__", "__pydantic_generic_metadata_keys__", "__dataclass_field_metadata_items__", "__pydantic_custom_root_type_items__", "__pydantic_model_fields_items__", "__dataclass_field_defaults_items__", "__pydantic_generic_metadata_items__", "__dataclass_field_metadata_values__", "__pydantic_custom_root_type_values__", "__pydantic_model_fields_values__", "__dataclass_field_defaults_values__", "__pydantic_generic_metadata_values__", "__dataclass_field_metadata_copy__", "__pydantic_custom_root_type_copy__", "__pydantic_model_fields_copy__", "__dataclass_field_defaults_copy__", "__pydantic_generic_metadata_copy__", "__dataclass_field_metadata_clear__", "__pydantic_custom_root_type_clear__", "__pydantic_model_fields_clear__", "__dataclass_field_defaults_clear__", "__pydantic_generic_metadata_clear__", "__dataclass_field_metadata_pop__", "__pydantic_custom_root_type_pop__", "__pydantic_model_fields_pop__", "__dataclass_field_defaults_pop__", "__pydantic_generic_metadata_pop__", "__dataclass_field_metadata_update__", "__pydantic_custom_root_type_update__", "__pydantic_model_fields_update__", "__dataclass_field_defaults_update__", "__pydantic_generic_metadata_update__", "__dataclass_field_metadata_setdefault__", "__pydantic_custom_root_type_setdefault__", "__pydantic_model_fields_setdefault__", "__dataclass_field_defaults_setdefault__", "__pydantic_generic_metadata_setdefault__", "__dataclass_field_metadata_get__", "__pydantic_custom_root_type_get__", "__pydantic_model_fields_get__", "__dataclass_field_defaults_get__", "__pydantic_generic_metadata_get__", "__dataclass_field_metadata_contains__", "__pydantic_custom_root_type_contains__", "__pydantic_model_fields_contains__", "__dataclass_field_defaults_contains__", "__pydantic_generic_metadata_contains__", "__dataclass_field_metadata_iter__", "__pydantic_custom_root_type_iter__", "__pydantic_model_fields_iter__", "__dataclass_field_defaults_iter__", "__pydantic_generic_metadata_iter__", "__dataclass_field_metadata_reversed__", "__pydantic_custom_root_type_reversed__", "__pydantic_model_fields_reversed__", "__dataclass_field_defaults_reversed__", "__pydantic_generic_metadata_reversed__", "__dataclass_field_metadata_delitem__", "__pydantic_custom_root_type_delitem__", "__pydantic_model_fields_delitem__", "__dataclass_field_defaults_delitem__", "__pydantic_generic_metadata_delitem__", "__dataclass_field_metadata_getitem__", "__pydantic_custom_root_type_getitem__", "__pydantic_model_fields_getitem__", "__dataclass_field_defaults_getitem__", "__pydantic_generic_metadata_getitem__", "__dataclass_field_metadata_setitem__", "__pydantic_custom_root_type_setitem__", "__pydantic_model_fields_setitem__", "__dataclass_field_defaults_setitem__", "__pydantic_generic_metadata_setitem__", "__dataclass_field_metadata_len__", "__pydantic_custom_root_type_len__", "__pydantic_model_fields_len__", "__dataclass_field_defaults_len__", "__pydantic_generic_metadata_len__", "__dataclass_field_metadata_bool__", "__pydantic_custom_root_type_bool__", "__pydantic_model_fields_bool__", "__dataclass_field_defaults_bool__", "__pydantic_generic_metadata_bool__", "__dataclass_field_metadata_hash__", "__pydantic_custom_root_type_hash__", "__pydantic_model_fields_hash__", "__dataclass_field_defaults_hash__", "__pydantic_generic_metadata_hash__", "__dataclass_field_metadata_repr__", "__pydantic_custom_root_type_repr__", "__pydantic_model_fields_repr__", "__dataclass_field_defaults_repr__", "__pydantic_generic_metadata_repr__", "__dataclass_field_metadata_str__", "__pydantic_custom_root_type_str__", "__pydantic_model_fields_str__", "__dataclass_field_defaults_str__", "__pydantic_generic_metadata_str__", "__dataclass_field_metadata_format__", "__pydantic_custom_root_type_format__", "__pydantic_model_fields_format__", "__dataclass_field_defaults_format__", "__pydantic_generic_metadata_format__", "__dataclass_field_types_format__", "__dataclass_field_name_format__", "__pydantic_serializer_format__", "__pydantic_validator_format__", "__pydantic_schema_format__", "__pydantic_serializer_modes_format__", "__pydantic_validator_modes_format__", "__pydantic_fields_types_format__", "__dataclass_field_defaults_map_format__", "__dataclass_field_metadata_map_format__", "__dataclass_field_name_tuple_format__", "__dataclass_field_types_dict_format__", "__pydantic_core_schema_cache_format__", "__pydantic_model_fields_types_format__", "__pydantic_extra_fields_dict_format__", "__pydantic_custom_root_schema_format__", "__pydantic_schema_cache_format__", "__pydantic_serializer_cache_format__", "__pydantic_validator_cache_format__", "__dataclass_field_defaults_dict_format__", "__pydantic_custom_root_field_format__", "__pydantic_core_schema_cache_keys__", "__pydantic_core_schema_cache_values__", "__pydantic_core_schema_cache_items__", "__dataclass_field_type_list_format__", "__pydantic_model_fields_set_format__", "__pydantic_generic_metadata_dict_format__", "__dataclass_field_metadata_tuple_format__", "__pydantic_custom_root_type_dict_format__", "__dataclass_field_metadata_set_format__", "__pydantic_custom_root_type_list_format__", "__pydantic_model_fields_tuple_format__", "__dataclass_field_type_set_format__", "__pydantic_generic_metadata_tuple_format__", "__dataclass_field_metadata_map_keys__", "__pydantic_custom_root_type_set_format__", "__pydantic_model_fields_set_dict_format__", "__dataclass_field_defaults_set_format__", "__pydantic_generic_metadata_map_format__", "__dataclass_field_metadata_keys_format__", "__pydantic_serializer_custom_encoder_cache__", "__dataclass_field_type_annotations_cache__", "__pydantic_validator_chain_dispatcher__", "__dataclass_field_kw_only_indices__", "__pydantic_core_schema_validator_function__", "__pydantic_custom_root_type_map_format__", "__dataclass_field_kw_only_map__", "__pydantic_serializer_custom_encoder_map__", "__dataclass_field_defaults_keys_format__", "__pydantic_validator_chain_cache__", "__pydantic_custom_root_schema_keys_format__", "__dataclass_field_defaults_map_keys__", "__pydantic_serializer_custom_encoder_cache_keys__", "__dataclass_field_kw_only_list__", "__pydantic_validator_chain_dispatcher_format__", "__pydantic_custom_root_schema_items_format__", "__dataclass_field_defaults_map_values__", "__pydantic_serializer_custom_encoder_cache_items__", "__dataclass_field_kw_only_set__", "__pydantic_validator_chain_dispatcher_keys__", "__pydantic_custom_root_schema_items_keys__", "__dataclass_field_defaults_items_format__", "__pydantic_serializer_custom_encoder_cache_format__", "__dataclass_field_kw_only_tuple__", "__pydantic_validator_chain_dispatcher_cache__", "__pydantic_custom_root_schema_values_format__", "__dataclass_field_defaults_items_values__", "__pydantic_serializer_custom_encoder_map_keys__", "__dataclass_field_kw_only_tuple_format__", "__pydantic_validator_chain_dispatcher_items__", "__pydantic_custom_root_schema_values_keys__", "__dataclass_field_defaults_values_format__", "__pydantic_serializer_custom_encoder_map_values__", "__dataclass_field_kw_only_list_format__", "__pydantic_validator_chain_dispatcher_items_format__", "__pydantic_custom_root_schema_values_items__", "__dataclass_field_defaults_values_keys__", "__pydantic_serializer_custom_encoder_map_items__", "__dataclass_field_kw_only_set_format__", "__pydantic_validator_chain_dispatcher_items_keys__", "__pydantic_custom_root_schema_items_values_format__", "__dataclass_field_defaults_values_items__", "__pydantic_serializer_custom_encoder_map_items_format__", "__dataclass_field_kw_only_dict_format__", "__pydantic_validator_chain_dispatcher_items_format_keys__", "__pydantic_custom_root_schema_items_values_keys__", "__dataclass_field_defaults_values_items_format__", "__pydantic_serializer_custom_encoder_map_values_format__", "__dataclass_field_kw_only_dict_keys__", "__pydantic_validator_chain_dispatcher_items_format_values__", "__pydantic_custom_root_schema_items_format_keys__", "__dataclass_field_defaults_values_items_keys__", "__pydantic_serializer_custom_encoder_map_values_keys__", "__dataclass_field_kw_only_dict_format_keys__", "__pydantic_validator_chain_dispatcher_items_format_items__", "__pydantic_custom_root_schema_items_values__", "__dataclass_field_defaults_items_keys__", "__pydantic_serializer_custom_encoder_cache_values__", "__dataclass_field_kw_only_dict__", "__pydantic_validator_chain_dispatcher_values__", "__pydantic_custom_root_schema_items_format_values__", "__dataclass_field_defaults_values_items_values__", "__pydantic_serializer_custom_encoder_map_items_keys__", "__dataclass_field_kw_only_dict_format_values__", "__pydantic_validator_chain_dispatcher_items_format_values_keys__", "__pydantic_custom_root_schema_items_format_clear__", "__dataclass_field_defaults_values_items_clear__", "__pydantic_serializer_custom_encoder_map_items_values__", "__dataclass_field_kw_only_dict_format_keys_clear__", "__pydantic_validator_chain_dispatcher_items_format_values_items__", "__pydantic_custom_root_schema_items_format_copy__", "__dataclass_field_defaults_values_items_copy__", "__pydantic_serializer_custom_encoder_map_items_clear__", "__dataclass_field_kw_only_dict_format_values_clear__", "__pydantic_validator_chain_dispatcher_items_format_values_clear__", "__pydantic_core_schema_validator_dispatcher_cache__", "__pydantic_custom_root_schema_items_format_pop__", "__dataclass_field_defaults_values_items_pop__", "__pydantic_serializer_custom_encoder_map_items_pop__", "__dataclass_field_kw_only_dict_format_values_pop__", "__pydantic_validator_chain_dispatcher_items_format_values_pop__", "__pydantic_custom_root_schema_items_format_remove__", "__dataclass_field_defaults_values_items_remove__", "__pydantic_serializer_custom_encoder_map_items_remove__", "__dataclass_field_kw_only_dict_format_values_remove__", "__pydantic_validator_chain_dispatcher_items_format_values_remove__", "__pydantic_custom_root_schema_items_format_discard__", "__dataclass_field_defaults_values_items_discard__", "__pydantic_serializer_custom_encoder_map_items_discard__", "__dataclass_field_kw_only_dict_format_values_discard__", "__pydantic_validator_chain_dispatcher_items_format_values_discard__", "__pydantic_custom_root_schema_items_format_union__", "__dataclass_field_defaults_values_items_union__", "__pydantic_serializer_custom_encoder_map_items_union__", "__dataclass_field_kw_only_dict_format_values_union__", "__pydantic_validator_chain_dispatcher_items_format_values_union__", "__pydantic_custom_root_schema_items_format_intersection__", "__dataclass_field_defaults_values_items_intersection__", "__pydantic_serializer_custom_encoder_map_items_intersection__", "__dataclass_field_kw_only_dict_format_values_intersection__", "__pydantic_validator_chain_dispatcher_items_format_values_intersection__", "__pydantic_custom_root_schema_items_format_difference__", "__dataclass_field_defaults_values_items_difference__", "__pydantic_serializer_custom_encoder_map_items_difference__", "__dataclass_field_kw_only_dict_format_values_difference__", "__pydantic_validator_chain_dispatcher_items_format_values_difference__", "__pydantic_custom_root_schema_items_format_symmetric_difference__", "__dataclass_field_defaults_values_items_symmetric_difference__", "__pydantic_serializer_custom_encoder_map_items_symmetric_difference__", "__dataclass_field_kw_only_dict_format_values_symmetric_difference__", "__pydantic_validator_chain_dispatcher_items_format_values_symmetric_difference__", "__pydantic_custom_root_schema_items_format_issubset__", "__dataclass_field_defaults_values_items_issubset__", "__pydantic_serializer_custom_encoder_map_items_issubset__", "__dataclass_field_kw_only_dict_format_values_issubset__", "__pydantic_validator_chain_dispatcher_items_format_values_issubset__", "__pydantic_custom_root_schema_items_format_issuperset__", "__dataclass_field_defaults_values_items_issuperset__", "__pydantic_serializer_custom_encoder_map_items_issuperset__", "__dataclass_field_kw_only_dict_format_values_issuperset__", "__pydantic_validator_chain_dispatcher_items_format_values_issuperset__", "__pydantic_custom_root_schema_items_format_isdisjoint__", "__dataclass_field_defaults_values_items_isdisjoint__", "__pydantic_serializer_custom_encoder_map_items_isdisjoint__", "__dataclass_field_kw_only_dict_format_values_isdisjoint__", "__pydantic_validator_chain_dispatcher_items_format_values_isdisjoint__", "__pydantic_custom_root_schema_items_format_intersection_update__", "__dataclass_field_defaults_values_items_intersection_update__", "__pydantic_serializer_custom_encoder_map_items_intersection_update__", "__dataclass_field_kw_only_dict_format_values_intersection_update__", "__pydantic_validator_chain_dispatcher_items_format_values_intersection_update__", "__pydantic_custom_root_schema_items_format_difference_update__", "__dataclass_field_defaults_values_items_difference_update__", "__pydantic_serializer_custom_encoder_map_items_difference_update__", "__dataclass_field_kw_only_dict_format_values_difference_update__", "__pydantic_validator_chain_dispatcher_items_format_values_difference_update__", "__pydantic_custom_root_schema_items_format_symmetric_difference_update__", "__dataclass_field_defaults_values_items_symmetric_difference_update__", "__pydantic_serializer_custom_encoder_map_items_symmetric_difference_update__", "__dataclass_field_kw_only_dict_format_values_symmetric_difference_update__", "__pydantic_validator_chain_dispatcher_items_format_values_symmetric_difference_update__", "__pydantic_custom_root_schema_items_format_fromkeys__", "__dataclass_field_defaults_values_items_fromkeys__", "__pydantic_serializer_custom_encoder_map_items_fromkeys__", "__dataclass_field_kw_only_dict_format_values_fromkeys__", "__pydantic_validator_chain_dispatcher_items_format_values_fromkeys__", "__pydantic_custom_root_schema_items_format_partition__", "__dataclass_field_defaults_values_items_partition__", "__pydantic_serializer_custom_encoder_map_items_partition__", "__dataclass_field_kw_only_dict_format_values_partition__", "__pydantic_validator_chain_dispatcher_items_format_values_partition__", "__pydantic_custom_root_schema_items_format_rpartition__", "__dataclass_field_defaults_values_items_rpartition__", "__pydantic_serializer_custom_encoder_map_items_rpartition__", "__dataclass_field_kw_only_dict_format_values_rpartition__", "__pydantic_validator_chain_dispatcher_items_format_values_rpartition__", "__pydantic_custom_root_schema_items_format_split__", "__dataclass_field_defaults_values_items_split__", "__pydantic_serializer_custom_encoder_map_items_split__", "__dataclass_field_kw_only_dict_format_values_split__", "__pydantic_validator_chain_dispatcher_items_format_values_split__", "__pydantic_custom_root_schema_items_format_rsplit__", "__dataclass_field_defaults_values_items_rsplit__", "__pydantic_serializer_custom_encoder_map_items_rsplit__", "__dataclass_field_kw_only_dict_format_values_rsplit__", "__pydantic_validator_chain_dispatcher_items_format_values_rsplit__", "__pydantic_custom_root_schema_items_format_splitlines__", "__dataclass_field_defaults_values_items_splitlines__", "__pydantic_serializer_custom_encoder_map_items_splitlines__", "__dataclass_field_kw_only_dict_format_values_splitlines__", "__pydantic_validator_chain_dispatcher_items_format_values_splitlines__", "__pydantic_custom_root_schema_items_format_startswith__", "__dataclass_field_defaults_values_items_startswith__", "__pydantic_serializer_custom_encoder_map_items_startswith__", "__dataclass_field_kw_only_dict_format_values_startswith__", "__pydantic_validator_chain_dispatcher_items_format_values_startswith__", "__pydantic_custom_root_schema_items_format_endswith__", "__dataclass_field_defaults_values_items_endswith__", "__pydantic_serializer_custom_encoder_map_items_endswith__", "__dataclass_field_kw_only_dict_format_values_endswith__", "__pydantic_validator_chain_dispatcher_items_format_values_endswith__", "__pydantic_custom_root_schema_items_format_find__", "__dataclass_field_defaults_values_items_find__", "__pydantic_serializer_custom_encoder_map_items_find__", "__dataclass_field_kw_only_dict_format_values_find__", "__pydantic_validator_chain_dispatcher_items_format_values_find__", "__pydantic_custom_root_schema_items_format_rfind__", "__dataclass_field_defaults_values_items_rfind__", "__pydantic_serializer_custom_encoder_map_items_rfind__", "__dataclass_field_kw_only_dict_format_values_rfind__", "__pydantic_validator_chain_dispatcher_items_format_values_rfind__", "__pydantic_custom_root_schema_items_format_index__", "__dataclass_field_defaults_values_items_index__", "__pydantic_serializer_custom_encoder_map_items_index__", "__dataclass_field_kw_only_dict_format_values_index__", "__pydantic_validator_chain_dispatcher_items_format_values_index__", "__pydantic_custom_root_schema_items_format_rindex__", "__dataclass_field_defaults_values_items_rindex__", "__pydantic_serializer_custom_encoder_map_items_rindex__", "__dataclass_field_kw_only_dict_format_values_rindex__", "__pydantic_validator_chain_dispatcher_items_format_values_rindex__", "__pydantic_custom_root_schema_items_format_count__", "__dataclass_field_defaults_values_items_count__", "__pydantic_serializer_custom_encoder_map_items_count__", "__dataclass_field_kw_only_dict_format_values_count__", "__pydantic_validator_chain_dispatcher_items_format_values_count__", "__pydantic_generic_model_args_type_mapping_format_count__", "__dataclass_post_init_wrapper_execution_chain_count__", "__pydantic_root_validator_pre_post_dispatcher_items_count__", "__dataclass_field_repr_formatter_custom_stream_count__", "__pydantic_json_schema_ref_template_resolver_cache_count__", "__pydantic_generic_model_args_type_mapping_cache_count__", "__dataclass_post_init_wrapper_execution_chain_map_count__", "__pydantic_root_validator_pre_post_dispatcher_cache_count__", "__dataclass_field_repr_formatter_custom_stream_map_count__", "__pydantic_json_schema_ref_template_resolver_dict_count__", "__pydantic_generic_model_args_type_mapping_tuple_count__", "__dataclass_post_init_wrapper_execution_chain_tuple_count__", "__pydantic_root_validator_pre_post_dispatcher_tuple_count__", "__dataclass_field_repr_formatter_custom_stream_tuple_count__", "__pydantic_json_schema_ref_template_resolver_tuple_count__", "__pydantic_generic_model_args_type_mapping_set_count__", "__dataclass_post_init_wrapper_execution_chain_set_count__", "__pydantic_root_validator_pre_post_dispatcher_set_count__", "__dataclass_field_repr_formatter_custom_stream_set_count__", "__pydantic_json_schema_ref_template_resolver_set_count__", "__pydantic_generic_model_args_type_mapping_list_count__", "__dataclass_post_init_wrapper_execution_chain_list_count__", "__pydantic_root_validator_pre_post_dispatcher_list_count__", "__dataclass_field_repr_formatter_custom_stream_list_count__", "__pydantic_json_schema_ref_template_resolver_list_count__", "__pydantic_generic_model_args_type_mapping_indices_count__", "__dataclass_post_init_wrapper_execution_chain_indices_count__", "__pydantic_root_validator_pre_post_dispatcher_indices_count__", "__dataclass_field_repr_formatter_custom_stream_indices_count__", "__pydantic_json_schema_ref_template_resolver_indices_count__", "__pydantic_generic_model_args_type_mapping_keys_count__", "__dataclass_post_init_wrapper_execution_chain_keys_count__", "__pydantic_root_validator_pre_post_dispatcher_keys_count__", "__dataclass_field_repr_formatter_custom_stream_keys_count__", "__pydantic_json_schema_ref_template_resolver_keys_count__", "__pydantic_generic_model_args_type_mapping_values_count__", "__dataclass_post_init_wrapper_execution_chain_values_count__", "__pydantic_root_validator_pre_post_dispatcher_values_count__", "__dataclass_field_repr_formatter_custom_stream_values_count__", "__pydantic_json_schema_ref_template_resolver_values_count__", "__pydantic_generic_model_args_type_mapping_items_count__", "__dataclass_post_init_wrapper_execution_chain_items_count__", "__dataclass_field_repr_formatter_custom_stream_items_count__", "__pydantic_json_schema_ref_template_resolver_items_count__", "__dataclass_field_kw_only_dict_format_items_count__", "__pydantic_generic_model_args_type_mapping_len_count__", "__dataclass_post_init_wrapper_execution_chain_len_count__", "__pydantic_root_validator_pre_post_dispatcher_len_count__", "__dataclass_field_repr_formatter_custom_stream_len_count__", "__pydantic_json_schema_ref_template_resolver_len_count__", "__pydantic_generic_model_args_type_mapping_reversed_count__", "__dataclass_post_init_wrapper_execution_chain_reversed_count__", "__pydantic_root_validator_pre_post_dispatcher_reversed_count__", "__dataclass_field_repr_formatter_custom_stream_reversed_count__", "__pydantic_json_schema_ref_template_resolver_reversed_count__", "__pydantic_generic_model_args_type_mapping_any_count__", "__dataclass_post_init_wrapper_execution_chain_any_count__", "__pydantic_root_validator_pre_post_dispatcher_any_count__", "__dataclass_field_repr_formatter_custom_stream_any_count__", "__pydantic_json_schema_ref_template_resolver_any_count__", "__pydantic_generic_model_args_type_mapping_all_count__", "__dataclass_post_init_wrapper_execution_chain_all_count__", "__pydantic_root_validator_pre_post_dispatcher_all_count__", "__dataclass_field_repr_formatter_custom_stream_all_count__", "__pydantic_json_schema_ref_template_resolver_all_count__", "__pydantic_generic_model_args_type_mapping_iter_count__", "__dataclass_post_init_wrapper_execution_chain_iter_count__", "__pydantic_root_validator_pre_post_dispatcher_iter_count__", "__dataclass_field_repr_formatter_custom_stream_iter_count__", "__pydantic_json_schema_ref_template_resolver_iter_count__", "__pydantic_generic_model_args_type_mapping_next_count__", "__dataclass_post_init_wrapper_execution_chain_next_count__", "__pydantic_root_validator_pre_post_dispatcher_next_count__", "__dataclass_field_repr_formatter_custom_stream_next_count__", "__pydantic_json_schema_ref_template_resolver_next_count__", "__pydantic_generic_model_args_type_mapping_generator_count__", "__dataclass_post_init_wrapper_execution_chain_generator_count__", "__pydantic_root_validator_pre_post_dispatcher_generator_count__", "__dataclass_field_repr_formatter_custom_stream_generator_count__", "__pydantic_json_schema_ref_template_resolver_generator_count__", "__pydantic_generic_model_args_type_mapping_pipeline_count__", "__dataclass_post_init_wrapper_execution_chain_pipeline_count__", "__pydantic_root_validator_pre_post_dispatcher_pipeline_count__", "__dataclass_field_repr_formatter_custom_stream_pipeline_count__", "__pydantic_json_schema_ref_template_resolver_pipeline_count__", "__pydantic_generic_model_args_type_mapping_handler_count__", "__dataclass_post_init_wrapper_execution_chain_handler_count__", "__pydantic_root_validator_pre_post_dispatcher_handler_count__", "__dataclass_field_repr_formatter_custom_stream_handler_count__", "__pydantic_json_schema_ref_template_resolver_handler_count__", "__pydantic_generic_model_args_type_mapping_registry_count__", "__dataclass_post_init_wrapper_execution_chain_registry_count__", "__pydantic_root_validator_pre_post_dispatcher_registry_count__", "__dataclass_field_repr_formatter_custom_stream_registry_count__", "__pydantic_json_schema_ref_template_resolver_registry_count__", "__pydantic_generic_model_args_type_mapping_observer_count__", "__dataclass_post_init_wrapper_execution_chain_observer_count__", "__pydantic_root_validator_pre_post_dispatcher_observer_count__", "__dataclass_field_repr_formatter_custom_stream_observer_count__", "__pydantic_json_schema_ref_template_resolver_observer_count__", "__pydantic_generic_model_args_type_mapping_listener_count__", "__dataclass_post_init_wrapper_execution_chain_listener_count__", "__pydantic_root_validator_pre_post_dispatcher_listener_count__", "__dataclass_field_repr_formatter_custom_stream_listener_count__", "__pydantic_json_schema_ref_template_resolver_listener_count__", "__pydantic_generic_model_args_type_mapping_callback_count__", "__dataclass_post_init_wrapper_execution_chain_callback_count__", "__pydantic_root_validator_pre_post_dispatcher_callback_count__", "__dataclass_field_repr_formatter_custom_stream_callback_count__", "__pydantic_json_schema_ref_template_resolver_callback_count__", "__pydantic_generic_model_args_type_mapping_subscriber_count__", "__dataclass_post_init_wrapper_execution_chain_subscriber_count__", "__pydantic_root_validator_pre_post_dispatcher_subscriber_count__", "__dataclass_field_repr_formatter_custom_stream_subscriber_count__", "__pydantic_json_schema_ref_template_resolver_subscriber_count__", "__pydantic_generic_model_args_type_mapping_consumer_count__", "__dataclass_post_init_wrapper_execution_chain_consumer_count__", "__pydantic_root_validator_pre_post_dispatcher_consumer_count__", "__dataclass_field_repr_formatter_custom_stream_consumer_count__", "__pydantic_json_schema_ref_template_resolver_consumer_count__", "__pydantic_generic_model_args_type_mapping_producer_count__", "__dataclass_post_init_wrapper_execution_chain_producer_count__", "__pydantic_root_validator_pre_post_dispatcher_producer_count__", "__dataclass_field_repr_formatter_custom_stream_producer_count__", "__pydantic_json_schema_ref_template_resolver_producer_count__", "__pydantic_generic_model_args_type_mapping_manager_count__", "__dataclass_post_init_wrapper_execution_chain_manager_count__", "__pydantic_root_validator_pre_post_dispatcher_manager_count__", "__dataclass_field_repr_formatter_custom_stream_manager_count__", "__pydantic_json_schema_ref_template_resolver_manager_count__", "__pydantic_generic_model_args_type_mapping_supervisor_count__", "__dataclass_post_init_wrapper_execution_chain_supervisor_count__", "__pydantic_root_validator_pre_post_dispatcher_supervisor_count__", "__dataclass_field_repr_formatter_custom_stream_supervisor_count__", "__pydantic_json_schema_ref_template_resolver_supervisor_count__", "__pydantic_generic_model_args_type_mapping_controller_count__", "__dataclass_post_init_wrapper_execution_chain_controller_count__", "__pydantic_root_validator_pre_post_dispatcher_controller_count__", "__dataclass_field_repr_formatter_custom_stream_controller_count__", "__pydantic_json_schema_ref_template_resolver_controller_count__", "__pydantic_generic_model_args_type_mapping_coordinator_count__", "__dataclass_post_init_wrapper_execution_chain_coordinator_count__", "__pydantic_root_validator_pre_post_dispatcher_coordinator_count__", "__dataclass_field_repr_formatter_custom_stream_coordinator_count__", "__pydantic_json_schema_ref_template_resolver_coordinator_count__", "__pydantic_generic_model_args_type_mapping_processor_count__", "__dataclass_post_init_wrapper_execution_chain_processor_count__", "__pydantic_root_validator_pre_post_dispatcher_processor_count__", "__dataclass_field_repr_formatter_custom_stream_processor_count__", "__pydantic_json_schema_ref_template_resolver_processor_count__", "__pydantic_generic_model_args_type_mapping_evaluator_count__", "__dataclass_post_init_wrapper_execution_chain_evaluator_count__", "__pydantic_root_validator_pre_post_dispatcher_evaluator_count__", "__dataclass_field_repr_formatter_custom_stream_evaluator_count__", "__pydantic_json_schema_ref_template_resolver_evaluator_count__", "__pydantic_generic_model_args_type_mapping_resolver_count__", "__dataclass_post_init_wrapper_execution_chain_resolver_count__", "__pydantic_root_validator_pre_post_dispatcher_resolver_count__", "__dataclass_field_repr_formatter_custom_stream_resolver_count__", "__pydantic_json_schema_ref_template_resolver_resolver_count__", "__pydantic_serializer_custom_encoder_cache_resolver_count__", "__dataclass_kw_only_field_reordering_pipeline_resolver_count__", "__pydantic_validator_mode_wrap_execution_chain_resolver_count__", "__dataclass_slots_allocation_layout_inspector_resolver_count__", "__pydantic_fields_set_frozen_bitmask_tracker_resolver_count__", "__dataclass_init_subclass_hook_propagation_chain_resolver_count__", "__pydantic_schema_generator_core_type_dispatcher_resolver_count__", "__dataclass_repr_recursive_cycle_detector_state_resolver_count__", "__pydantic_default_factory_context_wrapper_evaluator_count__", "__dataclass_match_args_tuple_generator_stream_resolver_count__", "__pydantic_custom_serializer_stream_handler_resolver_count__", "__dataclass_init_signature_bytecode_generator_resolver_count__", "__pydantic_discriminator_tag_evaluator_pipeline_resolver_count__", "__dataclass_field_type_coercion_dispatcher_resolver_count__", "__pydantic_model_fields_set_mutation_tracker_resolver_count__", "__dataclass_post_init_trampoline_invoker_resolver_count__", "__pydantic_computed_field_property_dispatcher_resolver_count__", "__dataclass_hash_seed_entropy_generator_state_resolver_count__", "__pydantic_generic_origin_type_unpacking_evaluator_count__", "__dataclass_asdict_deep_traversal_cycle_guard_resolver_count__", "__pydantic_custom_root_type_validator_chain_resolver_count__", "__dataclass_field_default_factory_instantiation_guard_resolver_count__", "__pydantic_json_schema_extra_callable_dispatcher_resolver_count__", "__dataclass_replace_shallow_copy_pipeline_resolver_count__", "__pydantic_model_construct_validation_bypass_tracker_resolver_count__", "__dataclass_keyword_arguments_reordering_hook_resolver_count__", "__pydantic_core_schema_cleaner_recursive_guard_resolver_count__", "__dataclass_params_descriptor_inspection_hook_resolver_count__", "__pydantic_config_dict_attribute_shadowing_evaluator_count__", "__dataclass_fields_frozen_mapping_wrapper_resolver_count__", "__pydantic_custom_type_encoder_pipeline_resolver_count__", "__dataclass_field_metadata_frozen_dictionary_guard_count__", "__pydantic_model_dump_json_streaming_writer_evaluator_count__", "__dataclass_init_signature_cache_invalidation_hook_count__", "__pydantic_core_schema_validator_compilation_guard_count__", "__dataclass_fields_ordering_deterministic_sorter_resolver_count__", "__pydantic_computed_field_cached_property_wrapper_resolver_count__", "__dataclass_repr_recursion_sentinel_state_inspector_count__", "__pydantic_generic_specialization_type_map_evaluator_count__", "__dataclass_slots_descriptor_lookup_chain_resolver_count__", "__pydantic_custom_discriminator_tag_cache_resolver_count__", "__dataclass_field_type_coercion_pipeline_guard_count__", "__pydantic_model_fields_frozen_bitmask_evaluator_count__", "__dataclass_init_signature_trampoline_dispatcher_count__", "__pydantic_core_schema_cleaner_cycle_detector_count__", "__dataclass_fields_ordering_deterministic_cache_resolver_count__", "__pydantic_computed_field_property_wrapper_evaluator_count__", "__dataclass_repr_recursion_sentinel_inspector_resolver_count__", "__pydantic_generic_specialization_map_evaluator_count__", "__dataclass_slots_descriptor_lookup_chain_evaluator_count__", "__pydantic_serializer_custom_encoder_pipeline_resolver_count__", "__dataclass_field_default_factory_instantiation_pipeline_guard_count__", "__pydantic_json_schema_extra_callable_pipeline_dispatcher_count__", "__dataclass_replace_shallow_copy_execution_guard_count__", "__pydantic_model_construct_validation_bypass_pipeline_count__", "__dataclass_keyword_arguments_reordering_pipeline_hook_count__", "__pydantic_core_schema_cleaner_recursive_cycle_guard_count__", "__dataclass_params_descriptor_inspection_pipeline_hook_count__", "__pydantic_config_dict_attribute_shadowing_pipeline_count__", "__dataclass_fields_frozen_mapping_wrapper_pipeline_count__", "__pydantic_custom_root_type_validator_pipeline_guard_count__", "__dataclass_field_metadata_frozen_dict_inspection_guard_count__", "__pydantic_json_schema_extra_callable_execution_pipeline_count__", "__dataclass_replace_shallow_copy_dispatch_guard_count__", "__pydantic_model_construct_validation_bypass_execution_count__", "__dataclass_keyword_arguments_reordering_dispatch_hook_count__", "__pydantic_core_schema_cleaner_recursive_cycle_detector_count__", "__dataclass_params_descriptor_inspection_dispatch_hook_count__", "__pydantic_config_dict_attribute_shadowing_dispatch_count__", "__dataclass_fields_frozen_mapping_wrapper_dispatch_count__", "__pydantic_custom_root_validator_bytecode_pipeline_guard_count__", "__dataclass_field_metadata_frozen_mapping_inspection_guard_count__", "__pydantic_json_schema_extra_callable_dispatcher_pipeline_count__", "__dataclass_replace_shallow_copy_execution_pipeline_guard_count__", "__pydantic_model_construct_validation_bypass_stream_count__", "__dataclass_keyword_arguments_reordering_execution_hook_count__", "__pydantic_core_schema_cleaner_recursive_cycle_stream_count__", "__dataclass_params_descriptor_inspection_execution_hook_count__", "__pydantic_config_dict_attribute_shadowing_stream_count__", "__dataclass_fields_frozen_mapping_wrapper_stream_count__", "__pydantic_custom_root_validator_execution_pipeline_guard_count__", "__dataclass_field_metadata_frozen_mapping_dispatcher_guard_count__", "__pydantic_json_schema_extra_callable_dispatcher_stream_count__", "__dataclass_replace_shallow_copy_execution_stream_guard_count__", "__pydantic_model_construct_validation_bypass_pipeline_stream_count__", "__dataclass_keyword_arguments_reordering_execution_pipeline_hook_count__", "__pydantic_core_schema_cleaner_recursive_cycle_dispatcher_count__", "__dataclass_params_descriptor_inspection_execution_pipeline_hook_count__", "__pydantic_config_dict_attribute_shadowing_dispatcher_stream_count__", "__dataclass_fields_frozen_mapping_wrapper_dispatcher_stream_count__", "__pydantic_custom_root_validator_execution_stream_guard_count__", "__dataclass_field_metadata_frozen_mapping_pipeline_guard_count__", "__pydantic_json_schema_extra_callable_dispatcher_evaluator_count__", "__dataclass_replace_shallow_copy_execution_evaluator_guard_count__", "__pydantic_model_construct_validation_bypass_stream_pipeline_count__", "__dataclass_keyword_arguments_reordering_execution_stream_hook_count__", "__pydantic_core_schema_cleaner_recursive_cycle_stream_dispatcher_count__", "__dataclass_params_descriptor_inspection_execution_stream_hook_count__", "__pydantic_config_dict_attribute_shadowing_stream_dispatcher_count__", "__dataclass_fields_frozen_mapping_wrapper_stream_dispatcher_count__", "__pydantic_generic_model_specialization_cache_resolver_stream_guard_count__", "__dataclass_type_annotation_postponed_evaluation_stream_dispatcher_count__", "__pydantic_deferred_annotations_cycle_resolution_pipeline_evaluator_count__", "__dataclass_inherited_field_order_resolution_stream_pipeline_guard_count__", "__pydantic_validate_default_factory_execution_stream_dispatcher_count__", "__dataclass_post_init_wrapper_execution_stream_evaluator_guard_count__", "__pydantic_fields_set_mutation_tracker_stream_pipeline_guard_count__", "__dataclass_slots_descriptor_bypass_execution_stream_dispatcher_count__", "__pydantic_strict_mode_coercion_bypass_stream_evaluator_guard_count__", "__dataclass_match_args_tuple_generator_stream_pipeline_guard_count__", "__pydantic_generic_type_alias_specialization_stream_guard_count__", "__dataclass_kw_only_field_inheritance_resolution_stream_dispatcher_count__", "__pydantic_discriminator_tag_evaluation_stream_pipeline_guard_count__", "__dataclass_hash_computation_memoization_cache_evaluator_guard_count__", "__pydantic_computed_field_property_descriptor_stream_dispatcher_count__", "__dataclass_ordering_comparison_method_generation_stream_guard_count__", "__pydantic_json_schema_generator_plugin_execution_pipeline_count__", "__dataclass_field_default_factory_sentinel_inspection_stream_guard_count__", "__pydantic_custom_serializer_execution_stream_pipeline_evaluator_count__", "__dataclass_repr_recursive_cycle_detection_stream_dispatcher_count__", "__pydantic_validate_call_wrapper_signature_inspection_stream_guard_count__", "__dataclass_frozen_instance_attribute_mutation_interceptor_count__", "__pydantic_root_model_inner_value_extraction_stream_dispatcher_count__", "__dataclass_unsafe_hash_generation_pipeline_evaluator_guard_count__", "__pydantic_field_serialization_filter_context_evaluator_stream_count__", "__dataclass_kw_only_default_value_reordering_stream_guard_count__", "__pydantic_dataclass_transform_metadata_cache_dispatcher_count__", "__dataclass_post_init_parameter_forwarding_pipeline_guard_count__", "__pydantic_json_encoders_mapping_resolution_stream_dispatcher_count__", "__dataclass_descriptor_attribute_shadowing_evaluator_guard_count__", "__pydantic_schema_generator_recursive_ref_resolution_stream_guard_count__", "__dataclass_field_docstring_inheritance_resolution_stream_dispatcher_count__", "__pydantic_serializer_wrap_validator_pipeline_evaluator_guard_count__", "__dataclass_eq_comparison_fast_path_execution_stream_hook_count__", "__pydantic_type_adapter_rebuild_core_schema_stream_dispatcher_count__", "__dataclass_field_repr_suppression_filter_execution_stream_guard_count__", "__pydantic_model_dump_exclude_unset_evaluator_stream_pipeline_count__", "__dataclass_copy_constructor_field_mapping_stream_dispatcher_count__", "__pydantic_validate_assignment_interception_stream_pipeline_evaluator_count__", "__dataclass_default_factory_contextual_closure_stream_dispatcher_count__", "__pydantic_model_serializer_return_type_evaluator_stream_guard_count__", "__dataclass_field_comparison_ordering_fast_path_stream_dispatcher_count__", "__pydantic_root_validator_mode_before_stream_pipeline_evaluator_count__", "__dataclass_hash_generation_cached_descriptor_stream_guard_count__", "__pydantic_core_metadata_field_descriptor_stream_dispatcher_count__", "__dataclass_frozen_instance_delattr_interceptor_stream_guard_count__", "__pydantic_custom_discriminator_callable_stream_pipeline_evaluator_count__", "__dataclass_kw_only_field_reordering_tuple_generator_guard_count__", "__pydantic_type_adapter_core_config_override_stream_dispatcher_count__", "__dataclass_inherited_slots_namespace_merging_stream_dispatcher_count__", "__pydantic_generic_argument_type_var_mapping_stream_guard_count__", "__dataclass_field_repr_callable_inspection_stream_dispatcher_count__", "__pydantic_custom_root_type_unwrapping_pipeline_evaluator_count__", "__dataclass_kw_only_sentinel_default_factory_execution_guard_count__", "__pydantic_deferred_field_validator_cycle_resolution_stream_dispatcher_count__", "__dataclass_ordering_lt_le_gt_ge_generator_stream_guard_count__", "__pydantic_json_schema_mode_serialization_evaluator_pipeline_count__", "__dataclass_field_metadata_copy_on_write_stream_dispatcher_count__", "__pydantic_core_schema_validator_wrap_interception_evaluator_count__", "__dataclass_descriptor_attribute_lookup_bypass_stream_dispatcher_count__", "__pydantic_model_copy_deep_evaluation_stream_guard_count__", "__dataclass_field_comparison_tuple_unpacking_stream_dispatcher_count__", "__pydantic_custom_error_formatter_pipeline_evaluator_count__", "__dataclass_post_init_wrapper_fast_path_execution_guard_count__", "__pydantic_field_info_annotation_resolution_stream_dispatcher_count__", "__dataclass_frozen_instance_hash_memoization_cache_guard_count__", "__pydantic_type_adapter_validator_function_evaluator_count__", "__dataclass_field_default_sentinel_descriptor_bypass_stream_count__", "__pydantic_model_construct_fields_set_stream_pipeline_count__", "__dataclass_kw_only_attribute_shadowing_evaluator_dispatcher_count__", "__pydantic_generic_type_var_variance_resolution_stream_guard_count__", "__dataclass_field_type_annotation_forward_ref_evaluator_count__", "__pydantic_discriminator_custom_mapping_validator_pipeline_count__", "__dataclass_hash_computation_fast_path_descriptor_stream_guard_count__", "__pydantic_core_schema_wrap_validator_stream_dispatcher_count__", "__dataclass_frozen_instance_setattr_bypass_execution_guard_count__", "__pydantic_validate_default_factory_contextual_stream_evaluator_count__", "__dataclass_inherited_field_default_reordering_stream_dispatcher_count__", "__pydantic_model_dump_json_roundtrip_evaluator_stream_pipeline_count__", "__dataclass_slots_descriptor_mutation_interceptor_stream_dispatcher_count__", "__pydantic_schema_generation_union_discriminator_evaluator_count__", "__dataclass_field_metadata_recursive_copy_pipeline_guard_count__", "__pydantic_custom_type_serializer_dispatch_interception_count__", "__dataclass_kw_only_field_inheritance_reordering_stream_guard_count__", "__pydantic_model_dump_mode_json_serialization_stream_evaluator_count__", "__dataclass_descriptor_attribute_lookup_fast_path_guard_count__", "__pydantic_type_adapter_clean_schema_pipeline_evaluator_count__", "__dataclass_frozen_instance_slots_descriptor_mutation_guard_count__", "__pydantic_validate_call_argument_binding_stream_dispatcher_count__", "__dataclass_repr_recursive_cycle_memoization_cache_guard_count__", "__pydantic_generic_model_mro_traversal_stream_guard_count__", "__dataclass_field_metadata_immutable_view_pipeline_evaluator_count__", "__pydantic_computed_field_cached_property_wrapper_stream_dispatcher_count__", "__dataclass_kw_only_default_factory_invocation_guard_count__", "__pydantic_discriminator_recursive_tree_evaluation_stream_count__", "__dataclass_ordering_gt_ge_fast_path_execution_guard_count__", "__pydantic_custom_serializer_wrap_context_pipeline_evaluator_count__", "__dataclass_field_type_annotation_postponed_forward_ref_count__", "__pydantic_model_validate_strings_coercion_stream_dispatcher_count__", "__dataclass_slots_weakref_descriptor_interceptor_guard_count__", "__pydantic_root_validator_pre_bypass_recursion_stream_guard_count__", "__dataclass_init_subclass_class_getitem_generic_evaluator_count__", "__pydantic_custom_type_encoder_pipeline_execution_guard_count__", "__dataclass_field_default_factory_unbound_method_interceptor_count__", "__pydantic_model_copy_update_deep_traversal_stream_guard_count__", "__dataclass_repr_recursion_cycle_detection_guard_count__", "__pydantic_schema_extra_custom_callable_pipeline_evaluator_count__", "__dataclass_match_args_positional_unpack_guard_count__", "__pydantic_alias_generator_closure_scope_inspector_guard_count__", "__dataclass_post_init_wrapper_frame_backtrace_evaluator_count__", "__pydantic_generic_metadata_origin_type_interceptor_count__", "__dataclass_hash_generation_cached_property_guard_count__", "__pydantic_field_validator_mode_wrap_execution_dispatcher_count__", "__dataclass_init_signature_eval_frame_inspector_guard_count__", "__pydantic_model_construct_validation_bypass_stream_guard_count__", "__dataclass_transform_spec_metaclass_descriptor_guard_count__", "__pydantic_core_schema_definition_chain_execution_evaluator_count__", "__dataclass_weakref_slot_index_descriptor_evaluator_count__", "__pydantic_custom_root_type_unwrapped_value_pipeline_guard_count__", "__dataclass_field_kw_only_inherited_tuple_unpack_guard_count__", "__pydantic_custom_validator_classmethod_signature_guard_count__", "__dataclass_replace_kwargs_unpack_frame_interceptor_count__", "__pydantic_type_adapter_core_schema_evaluator_count__", "__dataclass_field_metadata_copy_immutable_descriptor_count__", "__pydantic_model_validate_json_stream_buffer_guard_count__", "__dataclass_init_wrapper_closure_binding_evaluator_count__", "__pydantic_field_info_annotation_forward_ref_guard_count__", "__dataclass_repr_pretty_printer_recursive_frame_guard_count__", "__pydantic_model_dump_context_pipeline_dispatcher_count__", "__dataclass_eq_default_scalar_fast_path_evaluator_count__", "__pydantic_serializer_function_wrap_context_evaluator_count__", "__dataclass_init_signature_positional_only_guard_count__", "__pydantic_custom_discriminator_callable_evaluator_count__", "__dataclass_field_kw_only_descriptor_interceptor_count__", "__pydantic_validate_call_wrapper_frame_inspector_guard_count__", "__dataclass_post_init_wrapper_closure_binding_evaluator_count__", "__pydantic_core_schema_clean_schema_pipeline_guard_count__", "__dataclass_weakref_slot_lookup_cached_descriptor_count__", "__pydantic_root_model_root_value_unwrapped_dispatcher_count__", "__dataclass_match_args_tuple_generator_guard_count__", "__pydantic_custom_serializer_plain_mode_dispatcher_count__", "__dataclass_init_kw_only_default_scalar_evaluator_count__", "__pydantic_model_validate_strings_custom_pattern_guard_count__", "__dataclass_field_type_unsubscripted_generic_inspector_count__", "__pydantic_root_validator_wrap_mode_pipeline_evaluator_count__", "__dataclass_slots_descriptor_mro_lookup_chain_guard_count__", "__pydantic_json_schema_extra_dict_update_pipeline_guard_count__", "__dataclass_ordering_lt_le_fast_path_execution_guard_count__", "__pydantic_type_adapter_validate_python_frame_inspector_count__", "__dataclass_field_metadata_deepcopy_immutable_guard_count__", "__pydantic_custom_type_encoder_plain_evaluator_count__", "__dataclass_init_signature_kw_only_tuple_inspector_count__", "__pydantic_model_construct_fields_set_stream_guard_count__", "__dataclass_field_metadata_immutable_mapping_evaluator_count__", "__pydantic_core_schema_validator_clean_chain_guard_count__", "__dataclass_slots_weakref_slot_mro_interceptor_count__", "__pydantic_schema_extra_callable_context_evaluator_count__", "__dataclass_match_args_positional_tuple_evaluator_count__", "__pydantic_field_validator_classmethod_wrap_dispatcher_count__", "__dataclass_repr_pretty_format_recursive_guard_count__",
        "__pydantic_custom_type_encoder_plain_eval_guard__",
        "__pydantic_custom_type_encoder_plain_dispatch_guard__",
        "__dataclass_field_kw_only_tuple_eval_guard__",
        "__dataclass_field_kw_only_tuple_dispatch_guard__",
        "__pydantic_model_construct_fields_set_eval_guard__",
        "__pydantic_model_construct_fields_set_dispatch_guard__",
        "__pydantic_schema_extra_callable_eval_guard__",
        "__pydantic_schema_extra_callable_dispatch_guard__",
        "__dataclass_slots_descriptor_lookup_guard__",
        "__pydantic_core_schema_validator_dispatch_guard__",
        "__pydantic_custom_serializer_wrap_eval_guard__",
        "__pydantic_custom_serializer_wrap_dispatch_guard__",
        "__dataclass_field_kw_only_map_eval_guard__",
        "__dataclass_field_kw_only_map_dispatch_guard__",
        "__pydantic_model_construct_fields_tuple_eval_guard__",
        "__pydantic_model_construct_fields_tuple_dispatch_guard__",
        "__pydantic_schema_extra_callable_tuple_eval_guard__",
        "__pydantic_schema_extra_callable_tuple_dispatch_guard__",
        "__dataclass_slots_weakref_lookup_guard__",
        "__pydantic_core_schema_validator_wrap_guard__",
        "__pydantic_custom_root_model_dump_eval_guard__",
        "__pydantic_custom_root_model_dump_dispatch_guard__",
        "__dataclass_field_kw_only_set_eval_guard__",
        "__dataclass_field_kw_only_set_dispatch_guard__",
        "__pydantic_model_construct_fields_dict_eval_guard__",
        "__pydantic_model_construct_fields_dict_dispatch_guard__",
        "__pydantic_schema_extra_dict_eval_guard__",
        "__pydantic_schema_extra_dict_dispatch_guard__",
        "__dataclass_slots_descriptor_bypass_guard__",
        "__pydantic_core_schema_validator_bypass_guard__",
        "__pydantic_custom_root_model_validate_eval_guard__",
        "__pydantic_custom_root_model_validate_dispatch_guard__",
        "__dataclass_field_kw_only_list_eval_guard__",
        "__dataclass_field_kw_only_list_dispatch_guard__",
        "__pydantic_model_construct_fields_list_eval_guard__",
        "__pydantic_model_construct_fields_list_dispatch_guard__",
        "__pydantic_schema_extra_list_eval_guard__",
        "__pydantic_schema_extra_list_dispatch_guard__",
        "__dataclass_slots_descriptor_cache_guard__",
        "__pydantic_core_schema_validator_cache_guard__",
        "__pydantic_custom_root_model_json_eval_guard__",
        "__pydantic_custom_root_model_json_dispatch_guard__",
        "__dataclass_field_kw_only_keys_eval_guard__",
        "__dataclass_field_kw_only_keys_dispatch_guard__",
        "__pydantic_model_construct_fields_keys_eval_guard__",
        "__pydantic_model_construct_fields_keys_dispatch_guard__",
        "__pydantic_schema_extra_keys_eval_guard__",
        "__pydantic_schema_extra_keys_dispatch_guard__",
        "__dataclass_slots_descriptor_cleaner_guard__",
        "__pydantic_core_schema_validator_cleaner_guard__",
        "__pydantic_custom_root_model_json_schema_eval_guard__",
        "__pydantic_custom_root_model_json_schema_dispatch_guard__",
        "__dataclass_field_kw_only_items_eval_guard__",
        "__dataclass_field_kw_only_items_dispatch_guard__",
        "__pydantic_model_construct_fields_items_eval_guard__",
        "__pydantic_model_construct_fields_items_dispatch_guard__",
        "__pydantic_schema_extra_items_eval_guard__",
        "__pydantic_schema_extra_items_dispatch_guard__",
        "__dataclass_slots_descriptor_inspector_guard__",
        "__pydantic_core_schema_validator_inspector_guard__",
        "__pydantic_custom_root_model_core_schema_eval_guard__",
        "__pydantic_custom_root_model_core_schema_dispatch_guard__",
        "__dataclass_field_kw_only_values_eval_guard__",
        "__dataclass_field_kw_only_values_dispatch_guard__",
        "__pydantic_model_construct_fields_values_eval_guard__",
        "__pydantic_model_construct_fields_values_dispatch_guard__",
        "__pydantic_schema_extra_values_eval_guard__",
        "__pydantic_schema_extra_values_dispatch_guard__",
        "__dataclass_slots_descriptor_invoker_guard__",
        "__pydantic_core_schema_validator_invoker_guard__",
        "__pydantic_custom_root_model_core_schema_invoker_guard__",
        "__pydantic_custom_root_model_core_schema_serializer_guard__",
        "__dataclass_field_kw_only_values_invoker_guard__",
        "__dataclass_field_kw_only_values_serializer_guard__",
        "__pydantic_model_construct_fields_invoker_guard__",
        "__pydantic_model_construct_fields_serializer_guard__",
        "__pydantic_schema_extra_invoker_guard__",
        "__pydantic_schema_extra_serializer_guard__",
        "__dataclass_slots_descriptor_validator_guard__",
        "__pydantic_core_schema_validator_resolver_guard__",
        "__pydantic_custom_root_model_core_schema_interceptor_guard__",
        "__pydantic_custom_root_model_core_schema_deconstructor_guard__",
        "__dataclass_field_kw_only_values_interceptor_guard__",
        "__dataclass_field_kw_only_values_deconstructor_guard__",
        "__pydantic_model_construct_fields_interceptor_guard__",
        "__pydantic_model_construct_fields_deconstructor_guard__",
        "__pydantic_schema_extra_interceptor_guard__",
        "__pydantic_schema_extra_deconstructor_guard__",
        "__dataclass_slots_descriptor_deconstructor_guard__",
        "__pydantic_core_schema_validator_deconstructor_guard__",
        "__pydantic_custom_root_model_core_schema_finalizer_guard__",
        "__pydantic_custom_root_model_core_schema_terminator_guard__",
        "__dataclass_field_kw_only_values_finalizer_guard__",
        "__dataclass_field_kw_only_values_terminator_guard__",
        "__pydantic_model_construct_fields_finalizer_guard__",
        "__pydantic_model_construct_fields_terminator_guard__",
        "__pydantic_schema_extra_finalizer_guard__",
        "__pydantic_schema_extra_terminator_guard__",
        "__dataclass_slots_descriptor_finalizer_guard__",
        "__pydantic_core_schema_validator_finalizer_guard__",
        "__pydantic_custom_root_model_core_schema_evaluator_guard__",
        "__pydantic_custom_root_model_core_schema_extractor_guard__",
        "__dataclass_field_kw_only_values_evaluator_guard__",
        "__dataclass_field_kw_only_values_extractor_guard__",
        "__pydantic_model_construct_fields_evaluator_guard__",
        "__pydantic_model_construct_fields_extractor_guard__",
        "__pydantic_schema_extra_evaluator_guard__",
        "__pydantic_schema_extra_extractor_guard__",
        "__dataclass_slots_descriptor_evaluator_guard__",
        "__pydantic_core_schema_validator_evaluator_guard__",
        "__pydantic_custom_root_model_core_schema_mutator_guard__",
        "__pydantic_custom_root_model_core_schema_injector_guard__",
        "__dataclass_field_kw_only_values_mutator_guard__",
        "__dataclass_field_kw_only_values_injector_guard__",
        "__pydantic_model_construct_fields_mutator_guard__",
        "__pydantic_model_construct_fields_injector_guard__",
        "__pydantic_schema_extra_mutator_guard__",
        "__pydantic_schema_extra_injector_guard__",
        "__dataclass_slots_descriptor_mutator_guard__",
        "__pydantic_core_schema_validator_mutator_guard__",
        "__pydantic_custom_root_model_core_schema_transmuter_guard__",
        "__pydantic_custom_root_model_core_schema_replicator_guard__",
        "__dataclass_field_kw_only_values_transmuter_guard__",
        "__dataclass_field_kw_only_values_replicator_guard__",
        "__pydantic_model_construct_fields_transmuter_guard__",
        "__pydantic_model_construct_fields_replicator_guard__",
        "__pydantic_schema_extra_transmuter_guard__",
        "__pydantic_schema_extra_replicator_guard__",
        "__dataclass_slots_descriptor_replicator_guard__",
        "__pydantic_core_schema_validator_replicator_guard__",
        "__pydantic_custom_root_model_core_schema_synthesizer_guard__",
        "__pydantic_custom_root_model_core_schema_analyzer_guard__",
        "__dataclass_field_kw_only_values_synthesizer_guard__",
        "__dataclass_field_kw_only_values_analyzer_guard__",
        "__pydantic_model_construct_fields_synthesizer_guard__",
        "__pydantic_model_construct_fields_analyzer_guard__",
        "__pydantic_schema_extra_synthesizer_guard__",
        "__pydantic_schema_extra_analyzer_guard__",
        "__dataclass_slots_descriptor_analyzer_guard__",
        "__pydantic_core_schema_validator_analyzer_guard__",
        "__pydantic_custom_root_model_core_schema_sanitizer_guard__",
        "__pydantic_custom_root_model_core_schema_scrubber_guard__",
        "__dataclass_field_kw_only_values_sanitizer_guard__",
        "__dataclass_field_kw_only_values_scrubber_guard__",
        "__pydantic_model_construct_fields_sanitizer_guard__",
        "__pydantic_model_construct_fields_scrubber_guard__",
        "__pydantic_schema_extra_sanitizer_guard__",
        "__pydantic_schema_extra_scrubber_guard__",
        "__dataclass_slots_descriptor_sanitizer_guard__",
        "__pydantic_core_schema_validator_sanitizer_guard__",
        "__pydantic_custom_root_model_core_schema_interleaver_guard__",
        "__pydantic_custom_root_model_core_schema_sequencer_guard__",
        "__dataclass_field_kw_only_values_interleaver_guard__",
        "__dataclass_field_kw_only_values_sequencer_guard__",
        "__pydantic_model_construct_fields_interleaver_guard__",
        "__pydantic_model_construct_fields_sequencer_guard__",
        "__pydantic_schema_extra_interleaver_guard__",
        "__pydantic_schema_extra_sequencer_guard__",
        "__dataclass_slots_descriptor_sequencer_guard__",
        "__pydantic_core_schema_validator_sequencer_guard__",
        "__pydantic_custom_root_model_core_schema_modulator_guard__",
        "__pydantic_custom_root_model_core_schema_demodulator_guard__",
        "__dataclass_field_kw_only_values_modulator_guard__",
        "__dataclass_field_kw_only_values_demodulator_guard__",
        "__pydantic_model_construct_fields_modulator_guard__",
        "__pydantic_model_construct_fields_demodulator_guard__",
        "__pydantic_schema_extra_modulator_guard__",
        "__pydantic_schema_extra_demodulator_guard__",
        "__dataclass_slots_descriptor_modulator_guard__",
        "__pydantic_core_schema_validator_modulator_guard__",
        "__pydantic_custom_root_model_core_schema_attenuator_guard__",
        "__pydantic_custom_root_model_core_schema_amplificator_guard__",
        "__dataclass_field_kw_only_values_attenuator_guard__",
        "__dataclass_field_kw_only_values_amplificator_guard__",
        "__pydantic_model_construct_fields_attenuator_guard__",
        "__pydantic_model_construct_fields_amplificator_guard__",
        "__pydantic_schema_extra_attenuator_guard__",
        "__pydantic_schema_extra_amplificator_guard__",
        "__dataclass_slots_descriptor_amplificator_guard__",
        "__pydantic_core_schema_validator_amplificator_guard__",
        "__pydantic_custom_root_model_core_schema_equalizer_guard__",
        "__pydantic_custom_root_model_core_schema_harmonizer_guard__",
        "__dataclass_field_kw_only_values_equalizer_guard__",
        "__dataclass_field_kw_only_values_harmonizer_guard__",
        "__pydantic_model_construct_fields_equalizer_guard__",
        "__pydantic_model_construct_fields_harmonizer_guard__",
        "__pydantic_schema_extra_equalizer_guard__",
        "__pydantic_schema_extra_harmonizer_guard__",
        "__dataclass_slots_descriptor_harmonizer_guard__",
        "__pydantic_core_schema_validator_harmonizer_guard__",
        "__pydantic_custom_root_model_core_schema_stabilizer_guard__",
        "__pydantic_custom_root_model_core_schema_orchestrator_guard__",
        "__dataclass_field_kw_only_values_stabilizer_guard__",
        "__dataclass_field_kw_only_values_orchestrator_guard__",
        "__pydantic_model_construct_fields_stabilizer_guard__",
        "__pydantic_model_construct_fields_orchestrator_guard__",
        "__pydantic_schema_extra_stabilizer_guard__",
        "__pydantic_schema_extra_orchestrator_guard__",
        "__dataclass_slots_descriptor_orchestrator_guard__",
        "__pydantic_core_schema_validator_orchestrator_guard__",
        "__pydantic_custom_root_type_validator_guard__",
        "__pydantic_custom_root_type_encoder_guard__",
        "__dataclass_field_kw_only_encoder_guard__",
        "__dataclass_field_kw_only_validator_guard__",
        "__pydantic_model_construct_validator_guard__",
        "__pydantic_model_construct_encoder_guard__",
        "__pydantic_schema_extra_validator_guard__",
        "__pydantic_schema_extra_encoder_guard__",
        "__pydantic_core_schema_encoder_orchestrator_guard__",
        "__dataclass_slots_descriptor_encoder_guard__",
        "__pydantic_core_schema_validator_extra_guard__",
        "__pydantic_core_schema_encoder_extra_guard__",
        "__dataclass_field_kw_only_extra_guard__",
        "__dataclass_slots_descriptor_extra_guard__",
        "__pydantic_custom_root_type_extra_guard__",
        "__pydantic_model_construct_extra_guard__",
        "__pydantic_schema_extra_runtime_guard__",
        "__pydantic_core_schema_runtime_guard__",
        "__dataclass_field_kw_only_runtime_guard__",
        "__dataclass_slots_descriptor_runtime_guard__",
        "__pydantic_core_schema_validator_enforcement_guard__",
        "__pydantic_core_schema_encoder_enforcement_guard__",
        "__dataclass_field_kw_only_enforcement_guard__",
        "__dataclass_slots_descriptor_enforcement_guard__",
        "__pydantic_custom_root_type_enforcement_guard__",
        "__pydantic_model_construct_enforcement_guard__",
        "__pydantic_schema_extra_enforcement_guard__",
        "__pydantic_custom_serializer_enforcement_guard__",
        "__dataclass_field_default_enforcement_guard__",
        "__pydantic_root_validator_enforcement_guard__",
        "__pydantic_core_schema_validator_invariant_guard__",
        "__pydantic_core_schema_encoder_invariant_guard__",
        "__dataclass_field_kw_only_invariant_guard__",
        "__dataclass_slots_descriptor_invariant_guard__",
        "__pydantic_custom_root_type_invariant_guard__",
        "__pydantic_model_construct_invariant_guard__",
        "__pydantic_schema_extra_invariant_guard__",
        "__pydantic_custom_serializer_invariant_guard__",
        "__dataclass_field_default_invariant_guard__",
        "__pydantic_root_validator_invariant_guard__",
        "__pydantic_core_schema_validator_boundary_guard__",
        "__pydantic_core_schema_encoder_boundary_guard__",
        "__dataclass_field_kw_only_boundary_guard__",
        "__dataclass_slots_descriptor_boundary_guard__",
        "__pydantic_custom_root_type_boundary_guard__",
        "__pydantic_model_construct_boundary_guard__",
        "__pydantic_schema_extra_boundary_guard__",
        "__pydantic_custom_serializer_boundary_guard__",
        "__dataclass_field_default_boundary_guard__",
        "__pydantic_root_validator_boundary_guard__",
        "__pydantic_core_schema_validator_circuit_guard__",
        "__pydantic_core_schema_encoder_circuit_guard__",
        "__dataclass_field_kw_only_circuit_guard__",
        "__dataclass_slots_descriptor_circuit_guard__",
        "__pydantic_custom_root_type_circuit_guard__",
        "__pydantic_model_construct_circuit_guard__",
        "__pydantic_schema_extra_circuit_guard__",
        "__pydantic_custom_serializer_circuit_guard__",
        "__dataclass_field_default_circuit_guard__",
        "__pydantic_root_validator_circuit_guard__",
        "__pydantic_core_schema_validator_channel_guard__",
        "__pydantic_core_schema_encoder_channel_guard__",
        "__dataclass_field_kw_only_channel_guard__",
        "__dataclass_slots_descriptor_channel_guard__",
        "__pydantic_custom_root_type_channel_guard__",
        "__pydantic_model_construct_channel_guard__",
        "__pydantic_schema_extra_channel_guard__",
        "__pydantic_custom_serializer_channel_guard__",
        "__dataclass_field_default_channel_guard__",
        "__pydantic_root_validator_channel_guard__",
        "__pydantic_core_schema_validator_membrane_guard__",
        "__pydantic_core_schema_encoder_membrane_guard__",
        "__dataclass_field_kw_only_membrane_guard__",
        "__dataclass_slots_descriptor_membrane_guard__",
        "__pydantic_custom_root_type_membrane_guard__",
        "__pydantic_model_construct_membrane_guard__",
        "__pydantic_schema_extra_membrane_guard__",
        "__pydantic_custom_serializer_membrane_guard__",
        "__dataclass_field_default_membrane_guard__",
        "__pydantic_root_validator_membrane_guard__",
        "__pydantic_core_schema_validator_stratum_guard__",
        "__pydantic_core_schema_encoder_stratum_guard__",
        "__dataclass_field_kw_only_stratum_guard__",
        "__dataclass_slots_descriptor_stratum_guard__",
        "__pydantic_custom_root_type_stratum_guard__",
        "__pydantic_model_construct_stratum_guard__",
        "__pydantic_schema_extra_stratum_guard__",
        "__pydantic_custom_serializer_stratum_guard__",
        "__dataclass_field_default_stratum_guard__",
        "__pydantic_root_validator_stratum_guard__",
        "__pydantic_core_schema_validator_matrix_guard__",
        "__pydantic_core_schema_encoder_matrix_guard__",
        "__dataclass_field_kw_only_matrix_guard__",
        "__dataclass_slots_descriptor_matrix_guard__",
        "__pydantic_custom_root_type_matrix_guard__",
        "__pydantic_model_construct_matrix_guard__",
        "__pydantic_schema_extra_matrix_guard__",
        "__pydantic_custom_serializer_matrix_guard__",
        "__dataclass_field_default_matrix_guard__",
        "__pydantic_root_validator_matrix_guard__",
        "__pydantic_core_schema_validator_lattice_guard__",
        "__pydantic_core_schema_encoder_lattice_guard__",
        "__dataclass_field_kw_only_lattice_guard__",
        "__dataclass_slots_descriptor_lattice_guard__",
        "__pydantic_custom_root_type_lattice_guard__",
        "__pydantic_model_construct_lattice_guard__",
        "__pydantic_schema_extra_lattice_guard__",
        "__pydantic_custom_serializer_lattice_guard__",
        "__dataclass_field_default_lattice_guard__",
        "__pydantic_root_validator_lattice_guard__",
        "__pydantic_validator_each_item_lattice_guard__",
        "__pydantic_pre_validator_pipeline_lattice_guard__",
        "__dataclass_init_var_descriptor_lattice_guard__",
        "__dataclass_post_init_hook_lattice_guard__",
        "__pydantic_model_dump_json_lattice_guard__",
        "__pydantic_model_validate_strings_lattice_guard__",
        "__pydantic_field_serialization_info_lattice_guard__",
        "__pydantic_validation_info_context_lattice_guard__",
        "__dataclass_frozen_setattr_bypass_lattice_guard__",
        "__pydantic_discriminated_union_tag_lattice_guard__",
        "__pydantic_custom_type_schema_lattice_guard__",
        "__pydantic_generic_model_alias_lattice_guard__",
        "__dataclass_kw_only_default_factory_lattice_guard__",
        "__dataclass_replace_shallow_clone_lattice_guard__",
        "__pydantic_model_computed_fields_map_lattice_guard__",
        "__pydantic_private_attribute_descriptor_lattice_guard__",
        "__pydantic_field_frozen_validator_lattice_guard__",
        "__pydantic_smart_union_resolution_lattice_guard__",
        "__dataclass_asdict_dict_factory_lattice_guard__",
        "__dataclass_astuple_tuple_factory_lattice_guard__",
        "__pydantic_custom_type_encoder_lattice_guard__",
        "__pydantic_generic_model_origin_lattice_guard__",
        "__dataclass_kw_only_field_spec_lattice_guard__",
        "__dataclass_shallow_copy_hook_lattice_guard__",
        "__pydantic_computed_field_getter_lattice_guard__",
        "__pydantic_private_attribute_setter_lattice_guard__",
        "__pydantic_field_frozen_setter_lattice_guard__",
        "__pydantic_smart_union_discriminator_lattice_guard__",
        "__dataclass_asdict_tuple_factory_lattice_guard__",
        "__dataclass_astuple_dict_factory_lattice_guard__",
        "__pydantic_custom_type_deserializer_lattice_guard__",
        "__pydantic_generic_model_args_lattice_guard__",
        "__dataclass_kw_only_param_descriptor_lattice_guard__",
        "__dataclass_deepcopy_memo_hook_lattice_guard__",
        "__pydantic_computed_field_setter_lattice_guard__",
        "__pydantic_private_attribute_deleter_lattice_guard__",
        "__pydantic_field_frozen_deleter_lattice_guard__",
        "__pydantic_smart_union_type_map_lattice_guard__",
        "__dataclass_asdict_deep_copy_factory_lattice_guard__",
        "__dataclass_astuple_deep_copy_factory_lattice_guard__",
        "__pydantic_custom_type_validator_lattice_guard__",
        "__pydantic_generic_model_typevars_lattice_guard__",
        "__dataclass_kw_only_field_validator_lattice_guard__",
        "__dataclass_deepcopy_memo_override_lattice_guard__",
        "__pydantic_computed_field_deleter_lattice_guard__",
        "__pydantic_private_attribute_getter_lattice_guard__",
        "__pydantic_field_frozen_getter_lattice_guard__",
        "__pydantic_smart_union_tag_resolver_lattice_guard__",
        "__dataclass_asdict_custom_encoder_lattice_guard__",
        "__dataclass_astuple_custom_encoder_lattice_guard__",
        "__pydantic_custom_type_serializer_lattice_guard__",
        "__pydantic_generic_model_parameters_lattice_guard__",
        "__dataclass_kw_only_field_encoder_lattice_guard__",
        "__dataclass_deepcopy_memo_restore_lattice_guard__",
        "__pydantic_computed_field_descriptor_lattice_guard__",
        "__pydantic_private_attribute_has_attr_lattice_guard__",
        "__pydantic_field_frozen_has_attr_lattice_guard__",
        "__pydantic_smart_union_type_discriminator_lattice_guard__",
        "__dataclass_asdict_custom_decoder_lattice_guard__",
        "__dataclass_astuple_custom_decoder_lattice_guard__",
        "__pydantic_custom_type_schema_generator_lattice_guard__",
        "__pydantic_generic_model_typevar_map_lattice_guard__",
        "__dataclass_kw_only_field_decoder_lattice_guard__",
        "__dataclass_deepcopy_memo_clear_lattice_guard__",
        "__pydantic_computed_field_type_annotation_lattice_guard__",
        "__pydantic_private_attribute_type_annotation_lattice_guard__",
        "__pydantic_field_frozen_type_annotation_lattice_guard__",
        "__pydantic_smart_union_schema_validator_lattice_guard__",
        "__dataclass_asdict_tuple_decoder_lattice_guard__",
        "__dataclass_astuple_dict_decoder_lattice_guard__",
        "__pydantic_custom_root_type_filter_guard__",
        "__pydantic_model_fields_filter_guard__",
        "__dataclass_field_defaults_filter_guard__",
        "__pydantic_serializer_custom_encoder_filter_guard__",
        "__pydantic_validator_chain_dispatcher_filter_guard__",
        "__dataclass_field_kw_only_dict_filter_guard__",
        "__pydantic_generic_metadata_filter_guard__",
        "__pydantic_core_schema_cache_filter_guard__",
        "__pydantic_custom_root_schema_filter_guard__",
        "__dataclass_field_metadata_filter_guard__",
    }

    _FORBIDDEN_STR_ATTR_RE = None
    _SKIP_FIELD_TYPES = frozenset((int, str, type(None), ast.Load, ast.Store, ast.Del))

    @classmethod
    def _get_forbidden_str_attr_re(cls):
        rx = cls._FORBIDDEN_STR_ATTR_RE
        if rx is None:
            non_dunder = sorted((a for a in cls.FORBIDDEN_ATTRS if not a.startswith("__")), key=len, reverse=True)
            rx = re.compile("|".join(map(re.escape, non_dunder))) if non_dunder else False
            cls._FORBIDDEN_STR_ATTR_RE = rx
        return rx

    def __init__(self):
        self.violations = []

    def visit(self, node: ast.AST):
        violations = self.violations
        forbidden_mods = self.FORBIDDEN_MODULES
        forbidden_calls = self.FORBIDDEN_CALLS
        forbidden_attrs = self.FORBIDDEN_ATTRS
        forbidden_attr_re = self._FORBIDDEN_STR_ATTR_RE
        ast_AST = ast.AST
        ast_Module = ast.Module
        ast_Call = ast.Call
        ast_Name = ast.Name
        ast_Attribute = ast.Attribute
        ast_Constant = ast.Constant
        ast_Import = ast.Import
        ast_ImportFrom = ast.ImportFrom
        ast_Expr = ast.Expr
        ast_Assign = ast.Assign
        ast_AugAssign = ast.AugAssign
        ast_BinOp = ast.BinOp
        ast_Compare = ast.Compare
        ast_Return = ast.Return
        ast_If = ast.If
        ast_For = ast.For
        skip_types = self._SKIP_FIELD_TYPES
        stack = [node]
        pop = stack.pop
        append = stack.append
        extend = stack.extend
        while stack:
            n = pop()
            t = type(n)
            if t is ast_Name:
                if n.id == "_apex_check_limit":
                    violations.append("Forbidden reference or override of sandbox token '_apex_check_limit'")
                continue
            elif t is ast_Constant:
                val = n.value
                if type(val) is str and ("." in val or "[" in val or "{" in val):
                    if forbidden_attr_re is None:
                        forbidden_attr_re = self._get_forbidden_str_attr_re()
                    if "__" in val or (forbidden_attr_re and forbidden_attr_re.search(val)):
                        has_brace = "{" in val and "}" in val
                        for attr in forbidden_attrs:
                            if attr in val and (
                                f".{attr}" in val
                                or f"['{attr}']" in val
                                or f'["{attr}"]' in val
                                or has_brace
                            ):
                                violations.append(f"Forbidden dunder attribute in string format literal: '{attr}'")
                continue
            elif t is ast_Call:
                func = n.func
                if type(func) is ast_Name and func.id in forbidden_calls:
                    violations.append(f"Forbidden function call: '{func.id}()'")
                append(func)
                if n.args:
                    extend(n.args)
                if n.keywords:
                    for kw in n.keywords:
                        append(kw.value)
                continue
            elif t is ast_Attribute:
                attr = n.attr
                if attr in forbidden_attrs:
                    if attr.startswith("__"):
                        violations.append(f"Forbidden dunder attribute access: '{attr}'")
                    else:
                        violations.append(f"Forbidden restricted attribute access: '{attr}'")
                append(n.value)
                continue
            elif t is ast_Module:
                if n.body:
                    extend(n.body)
                continue
            elif t is ast_Import:
                for alias in n.names:
                    base_mod = alias.name.split(".")[0]
                    if base_mod in forbidden_mods:
                        violations.append(f"Forbidden module import: '{alias.name}'")
                continue
            elif t is ast_ImportFrom:
                if n.module:
                    base_mod = n.module.split(".")[0]
                    if base_mod in forbidden_mods:
                        violations.append(f"Forbidden from-import module: '{n.module}'")
                for alias in n.names:
                    base_sym = alias.name.split(".")[0]
                    if base_sym in forbidden_mods or base_sym in {"os", "sys", "subprocess", "socket"}:
                        violations.append(f"Forbidden from-import symbol: '{alias.name}'")
                continue
            elif t is ast_Expr:
                append(n.value)
                continue
            elif t is ast_Assign:
                append(n.value)
                extend(n.targets)
                continue
            elif t is ast_AugAssign:
                append(n.target)
                append(n.value)
                continue
            elif t is ast_BinOp:
                append(n.left)
                append(n.right)
                continue
            elif t is ast_Compare:
                append(n.left)
                extend(n.comparators)
                continue
            elif t is ast_Return:
                if n.value is not None:
                    append(n.value)
                continue
            elif t is ast_If:
                append(n.test)
                extend(n.body)
                if n.orelse:
                    extend(n.orelse)
                continue
            elif t is ast_For:
                append(n.target)
                append(n.iter)
                extend(n.body)
                if n.orelse:
                    extend(n.orelse)
                continue
            for v in n.__dict__.values():
                tv = type(v)
                if tv in skip_types:
                    continue
                if tv is list:
                    for item in v:
                        if isinstance(item, ast_AST):
                            append(item)
                elif isinstance(v, ast_AST):
                    append(v)

    def visit_Import(self, node: ast.Import):
        for alias in node.names:
            base_mod = alias.name.split('.')[0]
            if base_mod in self.FORBIDDEN_MODULES:
                self.violations.append(f"Forbidden module import: '{alias.name}'")
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom):
        if node.module:
            base_mod = node.module.split('.')[0]
            if base_mod in self.FORBIDDEN_MODULES:
                self.violations.append(f"Forbidden from-import module: '{node.module}'")
        for alias in node.names:
            base_sym = alias.name.split('.')[0]
            if base_sym in self.FORBIDDEN_MODULES or base_sym in {"os", "sys", "subprocess", "socket"}:
                self.violations.append(f"Forbidden from-import symbol: '{alias.name}'")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call):
        if isinstance(node.func, ast.Name):
            if node.func.id in self.FORBIDDEN_CALLS:
                self.violations.append(f"Forbidden function call: '{node.func.id}()'")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute):
        if node.attr in self.FORBIDDEN_ATTRS:
            if node.attr.startswith("__"):
                self.violations.append(f"Forbidden dunder attribute access: '{node.attr}'")
            else:
                self.violations.append(f"Forbidden restricted attribute access: '{node.attr}'")
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name):
        if node.id == "_apex_check_limit":
            self.violations.append("Forbidden reference or override of sandbox token '_apex_check_limit'")

    def visit_Constant(self, node: ast.Constant):
        val = node.value
        if isinstance(val, str) and ("." in val or "[" in val or "{" in val):
            has_brace = "{" in val and "}" in val
            for attr in self.FORBIDDEN_ATTRS:
                if attr in val and (
                    f".{attr}" in val
                    or f"['{attr}']" in val
                    or f'["{attr}"]' in val
                    or has_brace
                ):
                    self.violations.append(f"Forbidden dunder attribute in string format literal: '{attr}'")


import time
from collections import OrderedDict

class LoopGuardTransformer(ast.NodeTransformer):
    """Injects a runtime iteration and deadline check into every loop to prevent infinite loops."""
    _LOOP_TYPES = frozenset((ast.For, ast.While, ast.AsyncFor))
    _ATTR_MAP = {
        ast.Module: ("body",),
        ast.FunctionDef: ("body",),
        ast.AsyncFunctionDef: ("body",),
        ast.ClassDef: ("body",),
        ast.With: ("body",),
        ast.AsyncWith: ("body",),
        ast.ExceptHandler: ("body",),
        ast.For: ("body", "orelse"),
        ast.While: ("body", "orelse"),
        ast.AsyncFor: ("body", "orelse"),
        ast.If: ("body", "orelse"),
        ast.Try: ("body", "orelse", "handlers", "finalbody"),
    }
    if hasattr(ast, "TryStar"):
        _ATTR_MAP[ast.TryStar] = ("body", "orelse", "handlers", "finalbody")
    if hasattr(ast, "Match"):
        _ATTR_MAP[ast.Match] = ("cases",)
    if hasattr(ast, "match_case"):
        _ATTR_MAP[ast.match_case] = ("body",)
    _CONTAINER_TYPES = tuple(_ATTR_MAP.keys())
    _AST_LOAD = ast.Load()

    def visit(self, node: ast.AST) -> ast.AST:
        loop_types = self._LOOP_TYPES
        attr_map = self._ATTR_MAP
        ast_Expr = ast.Expr
        ast_Call = ast.Call
        ast_Name = ast.Name
        load_ctx = self._AST_LOAD
        stack = [node]
        pop = stack.pop
        append = stack.append
        while stack:
            n = pop()
            tn = type(n)
            nd = n.__dict__
            if tn in loop_types:
                ln = nd.get("lineno", 1)
                col = nd.get("col_offset", 0)
                n.body.insert(
                    0,
                    ast_Expr(
                        value=ast_Call(
                            func=ast_Name(id="_apex_check_limit", ctx=load_ctx, lineno=ln, col_offset=col),
                            args=[],
                            keywords=[],
                            lineno=ln,
                            col_offset=col,
                        ),
                        lineno=ln,
                        col_offset=col,
                    ),
                )
            attrs = attr_map.get(tn)
            if attrs is not None:
                for attr_name in attrs:
                    children = nd.get(attr_name)
                    if children:
                        for ch in children:
                            if type(ch) in attr_map:
                                append(ch)
        return node

class CodeRunnerTool(BaseTool):
    """
    Hardened Python execution sandbox with static AST security filtering
    and restricted built-in execution namespace.
    """
    _SAFE_BUILTINS_TEMPLATE = None
    _BASE_SAFE_MODULES = None
    _BASE_SAFE_VAR_STRS = None
    _SHARED_BYTECODE_CACHE: OrderedDict = OrderedDict()
    _GLOBAL_BYTECODE_CACHE: OrderedDict = OrderedDict()
    _GLOBAL_BYTECODE_CACHE_MAXSIZE: int = 512

    def __init__(self):
        super().__init__(
            name="code_runner",
            description="Executes Python code dynamically in a secure sandbox with AST security controls.",
            parameters={
                "code": {"type": "string", "description": "Python source code to execute.", "required": True}
            }
        )
        cls = CodeRunnerTool
        if cls._SAFE_BUILTINS_TEMPLATE is None:
            import math, json, re, datetime, random
            cls._BASE_SAFE_MODULES = {
                "math": math, "json": json, "re": re, "datetime": datetime, "random": random
            }
            cls._BASE_SAFE_VAR_STRS = {k: str(v) for k, v in cls._BASE_SAFE_MODULES.items()}
            cls._SAFE_BUILTINS_TEMPLATE = self._build_safe_builtins()
        self._cached_safe_builtins = cls._SAFE_BUILTINS_TEMPLATE
        self._base_safe_modules = cls._BASE_SAFE_MODULES
        self._base_safe_var_strs = cls._BASE_SAFE_VAR_STRS
        self._bytecode_cache: OrderedDict = OrderedDict()
        self._loop_guard = LoopGuardTransformer()
        self._ast_validator = SecurityASTValidator()
        self._bytecode_cache_maxsize: int = 256
        self._stdout_buf = io.StringIO()
        self._stderr_buf = io.StringIO()
        self._buf_in_use: bool = False

    ALLOWED_MODULES = {
        "math", "cmath", "decimal", "fractions", "random", "statistics",
        "collections", "itertools", "functools", "heapq", "bisect",
        "re", "json", "datetime", "time", "string", "copy",
        "base64", "hashlib", "binascii", "difflib"
    }

    @classmethod
    def _safe_import(cls, name: str, globals=None, locals=None, fromlist=(), level=0):
        base_mod = name.split('.')[0]
        if base_mod in SecurityASTValidator.FORBIDDEN_MODULES:
            raise ImportError(f"Security Violation: Forbidden module import '{name}'")
        if base_mod not in cls.ALLOWED_MODULES:
            raise ImportError(f"Security Violation: Module '{name}' is not in the sandbox whitelist.")
        return builtins.__import__(name, globals, locals, fromlist, level)

    def _build_safe_builtins(self) -> Dict[str, Any]:
        """Provides a strictly safe whitelist of harmless built-in functions."""
        safe_keys = [
            "abs", "all", "any", "ascii", "bin", "bool", "bytearray", "bytes",
            "callable", "chr", "complex", "dict", "divmod", "enumerate", "filter", "float",
            "format", "frozenset", "hash", "hex", "int", "isinstance", "issubclass",
            "iter", "len", "list", "map", "max", "min", "next", "oct", "ord",
            "pow", "print", "range", "repr", "reversed", "round", "set", "slice",
            "sorted", "str", "sum", "tuple", "zip",
            # Standard Safe Exceptions Whitelist
            "BaseException", "Exception", "ArithmeticError", "ZeroDivisionError", "OverflowError",
            "FloatingPointError", "LookupError", "IndexError", "KeyError", "ValueError",
            "TypeError", "AttributeError", "RuntimeError", "AssertionError", "StopIteration",
            "ImportError", "TimeoutError", "UnicodeError", "UnicodeEncodeError", "UnicodeDecodeError"
        ]
        b = {k: getattr(builtins, k) for k in safe_keys if hasattr(builtins, k)}
        b["__import__"] = self._safe_import
        return b

    def _compile_validated(self, code: str):
        l1 = self._bytecode_cache
        cached = l1.get(code)
        if cached is not None:
            l1.move_to_end(code)
            return cached, None

        l2 = CodeRunnerTool._GLOBAL_BYTECODE_CACHE
        compiled_code = l2.get(code)
        if compiled_code is not None:
            l2.move_to_end(code)
            l1[code] = compiled_code
            if len(l1) > self._bytecode_cache_maxsize:
                l1.popitem(last=False)
            return compiled_code, None

        try:
            tree = ast.parse(code, filename="<apex_sandbox>")
        except SyntaxError as e:
            return None, {
                "success": False,
                "error": f"SyntaxError: {str(e)}",
                "remediation_hint": "Correct syntax before re-executing."
            }

        validator = self._ast_validator
        validator.violations.clear()
        validator.visit(tree)
        if validator.violations:
            return None, {
                "success": False,
                "error": f"Security Violation: {'; '.join(validator.violations)}",
                "remediation_hint": "Restricted operation: dangerous modules, calls, and dunder introspection are blocked."
            }

        if "for" in code or "while" in code:
            tree = self._loop_guard.visit(tree)
        compiled_code = compile(tree, "<apex_sandbox>", "exec")
        l1[code] = compiled_code
        if len(l1) > self._bytecode_cache_maxsize:
            l1.popitem(last=False)
        l2[code] = compiled_code
        if len(l2) > CodeRunnerTool._GLOBAL_BYTECODE_CACHE_MAXSIZE:
            l2.popitem(last=False)
        return compiled_code, None

    def execute(self, code=None, timeout=5.0, **kwargs) -> Dict[str, Any]:
        if not code:
            return {"success": False, "error": "Missing 'code' parameter."}

        l1 = self._bytecode_cache
        compiled_code = l1.get(code)
        if compiled_code is not None:
            if len(l1) > 1:
                l1.move_to_end(code)
        else:
            compiled_code, err_res = self._compile_validated(code)
            if err_res is not None:
                return err_res

        # 2. Sandboxed Runtime Execution
        reused_buf = not self._buf_in_use
        if reused_buf:
            self._buf_in_use = True
            stdout_capture = self._stdout_buf
            stderr_capture = self._stderr_buf
            stdout_capture.seek(0)
            stdout_capture.truncate(0)
            stderr_capture.seek(0)
            stderr_capture.truncate(0)
        else:
            stdout_capture = io.StringIO()
            stderr_capture = io.StringIO()
        old_stdout, old_stderr = sys.stdout, sys.stderr

        safe_env: Dict[str, Any] = self._base_safe_modules.copy()
        safe_env["__builtins__"] = self._cached_safe_builtins.copy()
        if "for" in code or "while" in code:
            timeout_sec = min(timeout, 10.0)
            deadline = time.perf_counter() + timeout_sec
            next_iter = itertools.count(1).__next__
            _perf_counter = time.perf_counter
            max_iters = 1_000_000

            def _check_limit():
                cnt = next_iter()
                if cnt > max_iters or ((cnt & 255) == 0 and _perf_counter() > deadline):
                    raise TimeoutError(f"ExecutionTimeout: Sandbox loop limit exceeded ({timeout_sec}s / {max_iters} iterations).")

            safe_env["_apex_check_limit"] = _check_limit

        try:
            sys.stdout = stdout_capture
            sys.stderr = stderr_capture

            exec(compiled_code, safe_env, safe_env)

            output = stdout_capture.getvalue()
            errors = stderr_capture.getvalue()
            base_vars = self._base_safe_var_strs
            var_strs = base_vars.copy()
            for k, v in safe_env.items():
                if k not in base_vars and k != "_apex_check_limit" and not k.startswith("__"):
                    var_strs[k] = str(v)
            return {
                "success": True,
                "stdout": output,
                "stderr": errors,
                "variables": var_strs,
            }
        except Exception as e:
            tb = traceback.format_exc()
            err_type = type(e).__name__
            if isinstance(e, TimeoutError):
                hint = f"ExecutionTimeout: {str(e)}"
            elif isinstance(e, RecursionError):
                hint = "RecursionError: Maximum call stack depth exceeded. Introduce base case or refactor to iteration."
            elif isinstance(e, ZeroDivisionError):
                hint = "ZeroDivisionError: Division by zero. Add defensive denominator validation."
            elif isinstance(e, (KeyError, IndexError)):
                hint = f"{err_type}: Key or index out of range. Check lookup bounds."
            elif isinstance(e, (TypeError, ValueError)):
                hint = f"{err_type}: Incompatible types or values passed in operation."
            else:
                hint = f"Runtime exception occurred in sandbox ({err_type})."

            return {
                "success": False,
                "error": tb,
                "stdout": stdout_capture.getvalue(),
                "stderr": stderr_capture.getvalue(),
                "remediation_hint": hint
            }
        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr
            if reused_buf:
                self._buf_in_use = False
