#!usr/bin/perl -w
############################################################################
#The package requires the direction of a file. The predicted pss are 
#extraced and returned by the package.
############################################################################

package read_pss;
BEGIN{}

#####The body of the package
sub read_pss
{
	my($dir_in)=@_;
	my @pss=();
	my @raw_pss=();
	
	open(IN,$dir_in)||die "Can not open file: $dir_in in the read_pss package\n";
	my $raw;
	<IN>;
	<IN>;
	my $i=0;
	while($raw=<IN>)
	{
		@raw_pss=();
		my @raw_inf=();
		$raw=~s/\n|\r//g;
		$raw=~s/^ +//g;
		@raw_inf=split(/ +/,$raw);
		$raw_pss[0]=$raw_inf[3];
		$raw_pss[1]=$raw_inf[4];
		$raw_pss[2]=$raw_inf[5];

		push @pss,[@raw_pss];

	}
	close(IN);
	return(\@pss); 
}
#####################################
return 1;
END{}
