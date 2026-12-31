"""Score the additional images with the same external evaluation code."""
import judge,sys
assert judge.group=='focus'
judge.prefix='focus_read_'
if sys.argv[1]=='clip':judge.main()
else:judge.detect()
