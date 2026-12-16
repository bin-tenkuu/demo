package demo.apt;

/**
 * @author bin
 * @since 2026/10/15
 */
public interface TableInfo<T> {
    Class<T> type();

    short no();

    String name();

    String nameChn();

    Table table();

    T create();
}
