package demo.apt;

import lombok.AllArgsConstructor;

@AllArgsConstructor
public final class Column {
    public final Table table;
    public final int no;
    public final String name;
    public final String nameChn;
}
