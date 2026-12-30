from vhsdecode._pipeline import BlockCache
from vhsdecode.addons.gnuradioZMQ import ZMQSend, ZMQReceive


class DemodCacheTape:
    """Expose the native tape cache through the shared field reader API."""

    def __init__(
        self, rf, infile, loader, rf_args, cachesize=256, num_worker_threads=6,
        MTF_tolerance=0.05,
    ):
        self.rf = rf
        self.vulkan_rf = getattr(rf, "vulkan_rf", None)
        self.infile = infile
        self.loader = loader
        self.ended = False
        field_samples = int(rf.freq_hz / (rf.SysParams["FPS"] * 2)) + 1
        self._cache = BlockCache(
            rf.blocklen, rf.blockcut, rf.blockcut_end, field_samples,
            cachesize, num_worker_threads,
        )
        self.blocksize = self._cache.blocksize
        self._gnrc_afe = rf.options.gnrc_afe
        if self._gnrc_afe:
            self.zmqsend = ZMQSend()
            self.zmqreceive = ZMQReceive()
            print(
                "Open GNURadio with ZMQ REQ source set at tcp://localhost:%d and ZMQ REP sink set at tcp://*:%d"
                % (self.zmqsend.port, self.zmqreceive.port)
            )
            print(
                "The data stream will be of the float type at 40MSPS (40MHz sample rate)"
            )
            print(
                "It will send the raw RF for further processing prior to demodulation (useful for RF EQ discovery "
                "and group delay compensation)"
            )
            print(
                "You might want to do this in single threaded decode mode (-t 1 parameter) - TODO: might not work correctly with --no_resample yet."
            )

    def read(self, begin, length, MTF=0, getraw=False, forceredo=False):
        # MTF compensation only applies to LaserDisc.
        return self._cache.read(self, begin, length, bool(forceredo), getraw)

    def flush_demod(self):
        self._cache.flush()

    def setparams(self, params):
        self.flush_demod()
        for mapping in (self.rf.SysParams, self.rf.DecoderParams):
            mapping.update({key: value for key, value in params.items() if key in mapping})
        self.rf.computefilters()
        if self.vulkan_rf is not None:
            self.vulkan_rf.configure()

    def end(self):
        if not self.ended:
            self._cache.close()
            self.ended = True
            close = getattr(self.loader, "_close", None)
            if callable(close):
                close()
