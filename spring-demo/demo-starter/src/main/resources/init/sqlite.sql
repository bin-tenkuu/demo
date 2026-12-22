create table define_formula
(
    id          INTEGER not null
        primary key autoincrement,
    description TEXT not null,
    lua_script  TEXT not null,
    arg_count   INTEGER default 0,
    arg0        TEXT,
    type0       integer,
    arg1        TEXT,
    type1       integer,
    arg2        TEXT,
    type2       integer,
    arg3        TEXT,
    type3       integer,
    arg4        TEXT,
    type4       integer,
    arg5        TEXT,
    type5       integer,
    arg6        TEXT,
    type6       integer,
    arg7        TEXT,
    type7       integer,
    arg8        TEXT,
    type8       integer,
    arg9        TEXT,
    type9       integer
) strict;

-- auto-generated definition
create table define_formula_arg
(
    id         INTEGER not null
        constraint define_formula_arg_pk
            primary key,
    formula_id INTEGER not null,
    time_type  text not null,
    out_key    text not null,
    in_key0    TEXT,
    in_key1    TEXT,
    in_key2    TEXT,
    in_key3    TEXT,
    in_key4    TEXT,
    in_key5    TEXT,
    in_key6    TEXT,
    in_key7    TEXT,
    in_key8    TEXT,
    in_key9    TEXT,
    unique (out_key, time_type)
) strict;

create table define_meas
(
    id                   integer not null
        constraint define_meas_pk
            primary key,
    time_type            text not null,
    meas_key             text not null,
    name                 text,
    table_no             integer,
    column_no            integer,
    raw_key              text,
    history_table_name   text,
    history_value_name   text,
    history_quality_name text,
    history_time_name    text,
    history_id_name      text,
    unique (time_type, meas_key)
) strict;

