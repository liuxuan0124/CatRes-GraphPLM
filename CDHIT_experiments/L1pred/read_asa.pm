#!usr/bin/perl -w
############################################################################
#The package requires the direction of a file. The predicted pss are 
#extraced and returned by the package.
############################################################################

package read_asa;
BEGIN{}

#####The body of the package
sub read_asa
{
	my($dir_in)=@_;
	my @asa=();
	
	open(IN,$dir_in)||die "Can not open file: $dir_in in the read_asa package\n";
	my $raw;
	my $i=0;
	my $j=0;
	for($i=0;$i<18;$i++){<IN>;}

	while($raw=<IN>)
	{
		if(!($raw=~/-/))
		{
			my @raw_inf=();
			$raw=~s/\n|\r//g;
			#$raw=~s/^ +//g;
			@raw_inf=split(/\t/,$raw);
			$asa[$j]=$raw_inf[1]*0.01;
			$j++;
			<IN>;
		}
		else
		{while($raw=<IN>){<IN>;}}
	}
	close(IN);
	return(@asa); 
}
#####################################
return 1;
END{}
